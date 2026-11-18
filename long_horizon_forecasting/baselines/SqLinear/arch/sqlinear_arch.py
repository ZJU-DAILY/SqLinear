import torch
import torch.nn as nn


class FeatureMixer(nn.Module):
    def __init__(self, in_features, hidden_features, drop=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class HLI(nn.Module):
    """Hierarchical Linear Interaction block.

    Each block performs Inter-Patch Communication followed by
    Intra-Patch Refinement.
    """

    def __init__(self, hidden_size, num, size, rank, mlp_ratio=4.0):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.num, self.size = num, size

        # Inter-Patch Communication
        self.inter_patch_communication_norm = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.inter_patch_communication = FeatureMixer(hidden_size, hidden_size)
        self.inter_patch_communication_norm2 = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.inter_patch_feature_mixer = FeatureMixer(hidden_size, mlp_hidden_dim)

        # Intra-Patch Refinement
        self.intra_patch_refinement_norm = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.intra_patch_refinement = FeatureMixer(hidden_size, hidden_size)
        self.intra_patch_refinement_norm2 = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.intra_patch_feature_mixer = FeatureMixer(hidden_size, mlp_hidden_dim)

        self.low_proj1 = nn.Linear(num, rank, bias=False)
        self.low_proj2 = nn.Linear(rank, num, bias=False)

    def forward(self, x):
        batch_size, steps, _, dims = x.shape
        patch_num, patch_size = self.num, self.size
        assert patch_num * patch_size == x.shape[2]
        x = x.reshape(batch_size, steps, patch_num, patch_size, dims)

        x_inter = x.transpose(2, 3).reshape(batch_size * steps * patch_size, patch_num, dims)
        x_inter = self.inter_patch_communication(
            self.inter_patch_communication_norm(x_inter)
        )
        x_inter = self.low_proj2(self.low_proj1(x_inter.transpose(1, 2))).transpose(1, 2)
        x = x + x_inter.reshape(batch_size, steps, patch_size, patch_num, dims).transpose(2, 3)
        x = x + self.inter_patch_feature_mixer(
            self.inter_patch_communication_norm2(x)
        )

        x_intra = x.reshape(batch_size * steps * patch_num, patch_size, dims)
        x_intra = self.intra_patch_refinement(
            self.intra_patch_refinement_norm(x_intra)
        )
        x = x + x_intra.reshape(batch_size, steps, patch_num, patch_size, dims)
        x = x + self.intra_patch_feature_mixer(
            self.intra_patch_refinement_norm2(x)
        )

        return x.reshape(batch_size, steps, -1, dims)


class SqLinear(nn.Module):
    """
    Unified SqLinear model.

    All temporal-strategy choices are controlled explicitly by config:
    - use_instance_norm
    - use_tod_embedding
    - use_dow_embedding
    - use_node_embedding
    """

    def __init__(
        self,
        tem_patchsize,
        tem_patchnum,
        output_len,
        node_num,
        spa_patchsize,
        spa_patchnum,
        tod,
        dow,
        layers,
        input_dims,
        node_dims,
        tod_dims,
        dow_dims,
        ori_parts_idx,
        reo_parts_idx,
        reo_all_idx,
        rank=16,
        mlp_ratio=1.0,
        use_instance_norm=None,
        use_tod_embedding=None,
        use_dow_embedding=None,
        use_node_embedding=None,
        norm_eps=1e-5,
    ):
        super().__init__()
        if None in (
            use_instance_norm,
            use_tod_embedding,
            use_dow_embedding,
            use_node_embedding,
        ):
            raise ValueError(
                "SqLinear requires explicit config switches: "
                "use_instance_norm, use_tod_embedding, use_dow_embedding, use_node_embedding."
            )
        self.node_num = node_num
        self.tem_patchnum = tem_patchnum
        self.tod = tod
        self.dow = dow
        self.use_instance_norm = use_instance_norm
        self.norm_eps = norm_eps

        self.use_tod_embedding = bool(use_tod_embedding and tod_dims > 0)
        self.use_dow_embedding = bool(use_dow_embedding and dow_dims > 0)
        self.use_node_embedding = bool(use_node_embedding and node_dims > 0)

        dims = input_dims
        if self.use_tod_embedding:
            dims += tod_dims
        if self.use_dow_embedding:
            dims += dow_dims
        if self.use_node_embedding:
            dims += node_dims

        self.register_buffer(
            "ori_parts_idx",
            torch.as_tensor(ori_parts_idx, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "reo_parts_idx",
            torch.as_tensor(reo_parts_idx, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "reo_all_idx",
            torch.as_tensor(reo_all_idx, dtype=torch.long),
            persistent=False,
        )
        self.restore_direct = bool(
            self.reo_parts_idx.numel() == node_num
            and torch.equal(self.reo_parts_idx, torch.arange(node_num))
        )

        # Keep the raw value/TOD/DOW triplet input path unified across all
        # settings. Whether extra TOD/DOW embeddings are appended is determined
        # only by config switches.
        self.input_st_fc = nn.Conv2d(
            in_channels=3,
            out_channels=input_dims,
            kernel_size=(1, tem_patchsize),
            stride=(1, tem_patchsize),
            bias=True,
        )

        if self.use_node_embedding:
            self.node_emb = nn.Parameter(torch.empty(node_num, node_dims))
            nn.init.xavier_uniform_(self.node_emb)
        else:
            self.register_parameter("node_emb", None)

        if self.use_tod_embedding:
            self.time_in_day_emb = nn.Parameter(torch.empty(tod, tod_dims))
            nn.init.xavier_uniform_(self.time_in_day_emb)
        else:
            self.register_parameter("time_in_day_emb", None)

        if self.use_dow_embedding:
            self.day_in_week_emb = nn.Parameter(torch.empty(dow, dow_dims))
            nn.init.xavier_uniform_(self.day_in_week_emb)
        else:
            self.register_parameter("day_in_week_emb", None)

        self.spa_encoder = nn.ModuleList(
            [HLI(dims, spa_patchnum, spa_patchsize, rank, mlp_ratio=mlp_ratio) for _ in range(layers)]
        )

        self.regression_conv = nn.Conv2d(
            in_channels=tem_patchnum * dims,
            out_channels=output_len,
            kernel_size=(1, 1),
            bias=True,
        )

    def embedding(self, x, te):
        batch_size, _, _, _ = x.shape
        conv_input = torch.cat([x, te[..., 0:1], te[..., 1:2]], dim=-1).float()
        value_data = self.input_st_fc(conv_input.transpose(1, 3)).transpose(1, 3)
        time_steps = value_data.shape[1]

        features = [value_data]

        if self.use_tod_embedding:
            tod_idx = (te[:, -time_steps:, :, 0] * self.tod).long().clamp_(0, self.tod - 1)
            features.append(self.time_in_day_emb[tod_idx])

        if self.use_dow_embedding:
            dow_idx = (te[:, -time_steps:, :, 1] * self.dow).long().clamp_(0, self.dow - 1)
            features.append(self.day_in_week_emb[dow_idx])

        if self.use_node_embedding:
            node_emb = self.node_emb.view(1, 1, self.node_num, -1).expand(batch_size, time_steps, -1, -1)
            features.append(node_emb)

        return torch.cat(features, dim=-1)

    def forward(self, history_data: torch.Tensor, **kwargs) -> torch.Tensor:
        x = history_data[:, :, :, 0:1]
        te = history_data[:, :, :, 1:]

        if self.use_instance_norm:
            seq_mean = x.mean(dim=1, keepdim=True)
            seq_var = x.var(dim=1, keepdim=True, unbiased=False) + self.norm_eps
            scale = torch.sqrt(seq_var)
            model_input = (x - seq_mean) / scale
        else:
            seq_mean = None
            scale = None
            model_input = x

        embedded_x = self.embedding(model_input, te)
        rex = embedded_x.index_select(2, self.reo_all_idx)

        for block in self.spa_encoder:
            rex = block(rex)

        original = rex.new_zeros(rex.shape[0], rex.shape[1], self.node_num, rex.shape[-1])
        restore_src = rex if self.restore_direct else rex.index_select(2, self.reo_parts_idx)
        original.index_copy_(2, self.ori_parts_idx, restore_src)

        pred_y = self.regression_conv(
            original.transpose(2, 3).reshape(original.shape[0], -1, original.shape[2], 1)
        )

        if self.use_instance_norm:
            pred_y = pred_y * scale + seq_mean

        return pred_y
