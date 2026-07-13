import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones.vmamba import Backbone_VSSM


class SiameseVMambaAdapter(nn.Module):

    def __init__(self):
        super(SiameseVMambaAdapter, self).__init__()

        pretrained_path = '/mnt/ssd/sdb/Datasets/SARCD/MambaUQCD/pretrained/vssm_small_0229_ckpt_epoch_222.pth'


        self.backbone = Backbone_VSSM(
            out_indices=(0, 1, 2, 3),
            pretrained=None,
            norm_layer="ln2d",
            depths=[2, 2, 15, 2],
            dims=96,
            ssm_d_state=1,
            ssm_ratio=2.0,
            ssm_dt_rank="auto",
            ssm_act_layer="silu",
            ssm_conv=3,
            ssm_conv_bias=False,
            ssm_drop_rate=0.0,
            ssm_init="v0",
            forward_type="v05_noz",
            mlp_ratio=4.0,
            mlp_act_layer="gelu",
            mlp_drop_rate=0.0,
            drop_path_rate=0.3,
            patch_norm=True,
            downsample_version="v3",
            patchembed_version="v2",
            use_checkpoint=False,
            imgsize=256,
        )


        self._load_pretrained_weights(pretrained_path)

    def _load_pretrained_weights(self, ckpt_path):

        try:
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint

            model_dict = self.backbone.state_dict()


            filtered_dict = {}
            for k, v in state_dict.items():
                if 'classifier' in k or 'head' in k:
                    continue
                if k in model_dict and v.shape == model_dict[k].shape:
                    filtered_dict[k] = v


            model_dict.update(filtered_dict)
            self.backbone.load_state_dict(model_dict)

            print(f"Successfully loaded {len(filtered_dict)}/{len(state_dict)} pretrained weights")

        except Exception as e:
            print(f"Failed to load pretrained weights: {e}")
            print("Initializing backbone randomly.")


    def forward(self, x):


        return self.backbone(x)


class UCGF_Module(nn.Module):

    def __init__(self, channels):
        super(UCGF_Module, self).__init__()
        self.spatial_attn = nn.Conv2d(2, 1, 7, padding=3)
        self.sigmoid = nn.Sigmoid()

        self.alpha = nn.Parameter(torch.tensor(-10.0))
        self.beta = nn.Parameter(torch.tensor(-10.0))

    def forward(self, x, log_var_map, epistemic_map=None):


        attenuation_a = torch.sigmoid(-log_var_map)


        gate_a = 1 - torch.sigmoid(self.alpha) * (1 - attenuation_a)
        if epistemic_map is None:
            gate_e = 1.0
        else:
            gate_e = 1 - torch.sigmoid(self.beta) * epistemic_map
        x_weighted = x * gate_a * gate_e


        max_out, _ = torch.max(x_weighted, dim=1, keepdim=True)
        avg_out = torch.mean(x_weighted, dim=1, keepdim=True)
        spatial_w = self.sigmoid(self.spatial_attn(torch.cat([max_out, avg_out], dim=1)))

        return x_weighted * spatial_w + x


class MultiRelationDiff(nn.Module):

    def __init__(self, feat_channels=768, num_heads=8):
        super(MultiRelationDiff, self).__init__()


        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat_channels, num_heads=num_heads,
            dropout=0.0, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(feat_channels)


        self.fuse = nn.Sequential(
            nn.Conv2d(feat_channels * 3, feat_channels, 1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.GELU(),
            nn.Conv2d(feat_channels, feat_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.GELU(),
        )

    def forward(self, l4_A, l4_B):

        B, C, H, W = l4_A.shape


        diff_abs = torch.abs(l4_A - l4_B)


        diff_mul = l4_A * l4_B


        a_flat = l4_A.flatten(2).permute(0, 2, 1)
        b_flat = l4_B.flatten(2).permute(0, 2, 1)

        attn_out, _ = self.cross_attn(a_flat, b_flat, b_flat)
        attn_out = self.attn_norm(attn_out)

        diff_cross = (attn_out - a_flat).permute(0, 2, 1).view(B, C, H, W)


        feat_diff = self.fuse(torch.cat([diff_abs, diff_mul, diff_cross], dim=1))

        return feat_diff


class SimpleRelationDiff(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(SimpleRelationDiff, self).__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels * 3, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, feat_A, feat_B):
        diff_abs = torch.abs(feat_A - feat_B)
        diff_mul = feat_A * feat_B
        diff_signed = feat_A - feat_B
        return self.fuse(torch.cat([diff_abs, diff_mul, diff_signed], dim=1))


class MultiScaleRelationDiff(nn.Module):

    def __init__(self, out_channels=768):
        super(MultiScaleRelationDiff, self).__init__()
        self.diff1 = SimpleRelationDiff(in_channels=96, out_channels=96)
        self.diff2 = SimpleRelationDiff(in_channels=192, out_channels=192)
        self.diff3 = SimpleRelationDiff(in_channels=384, out_channels=384)

        self.diff4 = MultiRelationDiff(feat_channels=768, num_heads=8)

        self.proj1 = nn.Sequential(
            nn.Conv2d(96, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.proj2 = nn.Sequential(
            nn.Conv2d(192, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.proj3 = nn.Sequential(
            nn.Conv2d(384, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.proj4 = nn.Sequential(
            nn.Conv2d(768, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(192 * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, l1_A, l1_B, l2_A, l2_B, l3_A, l3_B, l4_A, l4_B):
        target_size = l1_A.shape[2:]

        d1 = self.proj1(self.diff1(l1_A, l1_B))
        d2 = self.proj2(self.diff2(l2_A, l2_B))
        d3 = self.proj3(self.diff3(l3_A, l3_B))
        d4 = self.proj4(self.diff4(l4_A, l4_B))

        d2 = F.interpolate(d2, size=target_size, mode='bilinear', align_corners=False)
        d3 = F.interpolate(d3, size=target_size, mode='bilinear', align_corners=False)
        d4 = F.interpolate(d4, size=target_size, mode='bilinear', align_corners=False)

        feat_diff = self.fuse(torch.cat([d1, d2, d3, d4], dim=1))
        return feat_diff


class AmbiguityUncertaintyHead(nn.Module):

    def __init__(self, feat_channels=768, hidden=128):
        super(AmbiguityUncertaintyHead, self).__init__()
        self.aux_head = nn.Sequential(
            nn.Conv2d(feat_channels, hidden, 3, 1, 1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 1),
        )
        self.diff_projs = nn.ModuleList([
            nn.Conv2d(96, 1, 1),
            nn.Conv2d(192, 1, 1),
            nn.Conv2d(384, 1, 1),
            nn.Conv2d(768, 1, 1),
        ])
        self.hfd_fuse = nn.Sequential(
            nn.Conv2d(4, 1, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, feat_diff, feats_A, feats_B):
        aux = self.aux_head(feat_diff)
        init_logit, latent_ambiguity = aux[:, :1], aux[:, 1:2]
        target_size = feat_diff.shape[2:]

        diff_maps = []
        for proj, feat_A, feat_B in zip(self.diff_projs, feats_A, feats_B):
            diff = torch.abs(feat_A - feat_B)
            diff = proj(diff)
            diff = F.interpolate(diff, size=target_size, mode='bilinear', align_corners=False)
            diff_maps.append(diff)

        hierarchical_discrepancy = self.hfd_fuse(torch.cat(diff_maps, dim=1))
        uncertainty = torch.sigmoid(latent_ambiguity + hierarchical_discrepancy)
        return init_logit, uncertainty


class DepthwiseSeparableExpert(nn.Module):

    def __init__(self, channels, kernel_size=3, dilation=1):
        super(DepthwiseSeparableExpert, self).__init__()
        padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size,
                padding=padding, dilation=dilation,
                groups=channels, bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class SemanticChangeExpert(nn.Module):

    def __init__(self, channels):
        super(SemanticChangeExpert, self).__init__()
        self.context = nn.Sequential(
            DepthwiseSeparableExpert(channels, kernel_size=5, dilation=1),
            DepthwiseSeparableExpert(channels, kernel_size=3, dilation=2),
        )

    def forward(self, x):
        return self.context(x)


class PseudoChangeSuppressionExpert(nn.Module):

    def __init__(self, channels, reduction=16):
        super(PseudoChangeSuppressionExpert, self).__init__()
        hidden = max(channels // reduction, 16)
        self.denoise = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.smooth_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        denoised = self.denoise(x)
        smooth = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        smooth = self.smooth_proj(smooth)
        y = denoised + smooth
        return y * self.se(y)


class BoundaryMisalignmentExpert(nn.Module):

    def __init__(self, channels):
        super(BoundaryMisalignmentExpert, self).__init__()
        self.edge_gate = nn.Sequential(
            nn.Conv2d(2, 1, 3, 1, 1),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x):
        low_freq = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high_freq = x - low_freq
        max_out, _ = torch.max(high_freq.abs(), dim=1, keepdim=True)
        avg_out = torch.mean(high_freq.abs(), dim=1, keepdim=True)
        edge_weight = self.edge_gate(torch.cat([max_out, avg_out], dim=1))
        boundary_feat = high_freq * edge_weight
        return self.refine(torch.cat([x, boundary_feat], dim=1))


class UQGuidedMoERefiner(nn.Module):

    def __init__(self, channels=768, num_experts=3, hidden=128, temperature_lambda=0.8):
        super(UQGuidedMoERefiner, self).__init__()
        if num_experts != 3:
            raise ValueError("UQGuidedMoERefiner currently uses exactly 3 semantic experts.")
        self.temperature_lambda = temperature_lambda
        self.experts = nn.ModuleList([
            SemanticChangeExpert(channels),
            PseudoChangeSuppressionExpert(channels),
            BoundaryMisalignmentExpert(channels),
        ])
        self.num_experts = len(self.experts)
        self.gate = nn.Sequential(
            nn.Conv2d(channels + 1, hidden, 3, 1, 1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, self.num_experts, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.residual_scale = nn.Parameter(torch.tensor(-2.0))

    def forward(self, feat_diff, uncertainty_map):
        if uncertainty_map.shape[2:] != feat_diff.shape[2:]:
            uncertainty_map = F.interpolate(
                uncertainty_map, size=feat_diff.shape[2:],
                mode='bilinear', align_corners=False,
            )

        logits = self.gate(torch.cat([feat_diff, uncertainty_map], dim=1))
        temperature = 1.0 + self.temperature_lambda * uncertainty_map.clamp(0.0, 1.0)
        weights = torch.softmax(logits / temperature, dim=1)

        expert_outputs = torch.stack([expert(feat_diff) for expert in self.experts], dim=1)
        mixed = (weights.unsqueeze(2) * expert_outputs).sum(dim=1)
        refined = self.out_proj(mixed)

        scale = torch.sigmoid(self.residual_scale)
        feat_refined = feat_diff + scale * refined
        return feat_refined, weights


class UABCD(nn.Module):
    def __init__(self, num_classes):
        super(UABCD, self).__init__()
        channel = 128


        self.backbone = SiameseVMambaAdapter()


        self.conv1 = BasicConv2d(2*96, 96, 1)
        self.conv2 = BasicConv2d(2*192, 192, 1)
        self.conv3 = BasicConv2d(2*384, 384, 1)
        self.conv4 = BasicConv2d(2*768, 768, 1)

        self.conv_4 = BasicConv2d(768, channel, 3, 1, 1)
        self.conv_3 = BasicConv2d(384, channel, 3, 1, 1)
        self.conv_2 = BasicConv2d(192, channel, 3, 1, 1)
        self.conv_1 = BasicConv2d(96, channel, 3, 1, 1)


        self.multi_diff = MultiScaleRelationDiff(out_channels=768)
        self.uncertainty_head = AmbiguityUncertaintyHead(feat_channels=768)
        self.uq_moe_refiner = UQGuidedMoERefiner(channels=768)


        self.decoder = Refined_Decoder(num_classes)

    def extract_features(self, A, B):

        l1_A, l2_A, l3_A, l4_A = self.backbone(A)
        l1_B, l2_B, l3_B, l4_B = self.backbone(B)


        feat_diff = self.multi_diff(l1_A, l1_B, l2_A, l2_B, l3_A, l3_B, l4_A, l4_B)
        aux_logit, uncertainty_map = self.uncertainty_head(
            feat_diff,
            [l1_A, l2_A, l3_A, l4_A],
            [l1_B, l2_B, l3_B, l4_B],
        )
        feat_diff, moe_weights = self.uq_moe_refiner(feat_diff, uncertainty_map)


        layer_1 = self.conv_1(self.conv1(torch.cat((l1_A, l1_B), dim=1)))
        layer_2 = self.conv_2(self.conv2(torch.cat((l2_A, l2_B), dim=1)))
        layer_3 = self.conv_3(self.conv3(torch.cat((l3_A, l3_B), dim=1)))
        layer_4 = self.conv_4(self.conv4(torch.cat((l4_A, l4_B), dim=1)))

        return {
            'l1': layer_1,
            'l2': layer_2,
            'l3': layer_3,
            'l4': layer_4,
            'feat_diff': feat_diff,
            'aux_logit': aux_logit,
            'uncertainty_map': uncertainty_map,
            'moe_weights': moe_weights,
        }

    def decode_with_uncertainty(self, features, epistemic_map=None):
        if epistemic_map is None:
            epistemic_map = features.get('uncertainty_map', None)
        refined_pred, aleatoric_log_var = self.decoder(
            features['l4'], features['l3'], features['l2'], features['l1'],
            features['feat_diff'], epistemic_map
        )
        return refined_pred, aleatoric_log_var

    def forward(self, A, B, y=None, epistemic_map=None):
        features = self.extract_features(A, B)
        refined_pred, aleatoric_log_var = self.decode_with_uncertainty(
            features, epistemic_map
        )
        return refined_pred, features['feat_diff'], aleatoric_log_var


class Refined_Decoder(nn.Module):
    def __init__(self, num_classes, feat_channels=768):
        super(Refined_Decoder, self).__init__()
        channel = 128


        self.ale4 = nn.Sequential(
            nn.Conv2d(feat_channels, channel, 3, 1, 1),
            nn.GroupNorm(8, channel),
            nn.LeakyReLU(0.2),
        )
        self.ale3 = nn.Sequential(
            nn.Conv2d(channel, channel, 3, 1, 1),
            nn.GroupNorm(8, channel),
            nn.LeakyReLU(0.2),
        )
        self.ale2 = nn.Sequential(
            nn.Conv2d(channel, channel // 2, 3, 1, 1),
            nn.GroupNorm(4, channel // 2),
            nn.LeakyReLU(0.2),
        )
        self.ale1 = nn.Sequential(
            nn.Conv2d(channel // 2, channel // 2, 3, 1, 1),
            nn.GroupNorm(4, channel // 2),
            nn.LeakyReLU(0.2),
        )
        self.skip3 = nn.Conv2d(channel, channel, 1)
        self.skip2 = nn.Conv2d(channel, channel, 1)
        self.skip1 = nn.Conv2d(channel, channel // 2, 1)
        self.aleatoric_out = nn.Conv2d(channel // 2, 1, 1)


        self.UCGF4 = UCGF_Module(channel)
        self.UCGF3 = UCGF_Module(channel)
        self.UCGF2 = UCGF_Module(channel)
        self.UCGF1 = UCGF_Module(channel)

        self.Fusion4 = AggUnit(channel)
        self.Fusion3 = AggUnit(channel)
        self.Fusion2 = AggUnit(channel)
        self.Fusion1 = AggUnit(channel)

        self.out_conv = nn.Sequential(
            nn.Conv2d(channel, 64, 3, 1, 1),
            nn.Upsample(scale_factor=2, mode='bilinear'),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(32, num_classes, 1)
        )

    def forward(self, l4, l3, l2, l1, feat_diff, epistemic_map=None):


        feat_diff_l2 = F.interpolate(feat_diff, size=l2.shape[2:], mode='bilinear', align_corners=True)
        a2_seed = self.ale4(feat_diff_l2)
        a3 = F.interpolate(a2_seed, size=l3.shape[2:], mode='bilinear', align_corners=True) + self.skip3(l3)
        a3 = self.ale3(a3)
        a2 = F.interpolate(a3, size=l2.shape[2:], mode='bilinear', align_corners=True) + self.skip2(l2) + a2_seed
        a2 = self.ale2(a2)
        a1 = F.interpolate(a2, size=l1.shape[2:], mode='bilinear', align_corners=True) + self.skip1(l1)
        a1 = self.ale1(a1)
        aleatoric_map = self.aleatoric_out(a1)


        unc_4 = F.interpolate(aleatoric_map, size=l4.shape[2:], mode='bilinear', align_corners=True)
        unc_3 = F.interpolate(aleatoric_map, size=l3.shape[2:], mode='bilinear', align_corners=True)
        unc_2 = F.interpolate(aleatoric_map, size=l2.shape[2:], mode='bilinear', align_corners=True)
        unc_1 = F.interpolate(aleatoric_map, size=l1.shape[2:], mode='bilinear', align_corners=True)

        epi_4 = epi_3 = epi_2 = epi_1 = None
        if epistemic_map is not None:
            epi_4 = F.interpolate(epistemic_map, size=l4.shape[2:], mode='bilinear', align_corners=True)
            epi_3 = F.interpolate(epistemic_map, size=l3.shape[2:], mode='bilinear', align_corners=True)
            epi_2 = F.interpolate(epistemic_map, size=l2.shape[2:], mode='bilinear', align_corners=True)
            epi_1 = F.interpolate(epistemic_map, size=l1.shape[2:], mode='bilinear', align_corners=True)

        l4 = self.UCGF4(l4, unc_4, epi_4)
        l3 = self.UCGF3(l3, unc_3, epi_3)
        l2 = self.UCGF2(l2, unc_2, epi_2)
        l1 = self.UCGF1(l1, unc_1, epi_1)

        Fusion = self.Fusion4(l4)
        Fusion = self.Fusion3(Fusion, l3)
        Fusion = self.Fusion2(Fusion, l2)
        Fusion = self.Fusion1(Fusion, l1)

        return self.out_conv(Fusion), aleatoric_map


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.bn(self.conv(x)))

class ResidualConvUnit(nn.Module):
    def __init__(self, features):
        super(ResidualConvUnit, self).__init__()
        self.c1 = nn.Conv2d(features, features, 3, 1, 1)
        self.c2 = nn.Conv2d(features, features, 3, 1, 1)
        self.relu = nn.ReLU(True)
    def forward(self, x): return self.c2(self.relu(self.c1(self.relu(x)))) + x

class AggUnit(nn.Module):
    def __init__(self, features):
        super(AggUnit, self).__init__()
        self.r1 = ResidualConvUnit(features)
        self.r2 = ResidualConvUnit(features)
    def forward(self, *xs):
        out = xs[0]
        if len(xs) == 2: out += self.r1(xs[1])
        out = self.r2(out)
        return F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=True)
