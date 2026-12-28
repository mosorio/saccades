# %%
import numpy as np
import math
import torch
from torch import nn
from scipy.stats import special_ortho_group, multivariate_normal
from prettytable import PrettyTable
from modules import RNN, GRU, GRUPostNorm, LSTM, ConvNet, MultRNN, MultiplicativeLayer, SparseLinear
import ventral_models as vmod
from skimage.transform import warp_polar, rotate
import multifield_coverage


def choose_model(config, model_dir):
    # Prepare model arguments
    model_type = config.model_type
    device = config.device
    max_num = config.max_num
    no_symbol = True if config.shape_input == 'parametric' else False
    drop = config.dropout
    n_classes = max_num - config.min_num + 1
    if 'unique' in config.challenge:
        n_classes = 3
    elif 'distract' in config.challenge and config.target_type == 'all':
        n_classes = n_classes + 2

    n_shapes = 2 if config.same and config.sort else 25 # 20 or 25
    if config.ventral is not None:
        ventral = config.ventral
        #ventral = model_dir + '/ventral/' + config.ventral
    else:
        ventral = None
    finetune = True if 'finetune' in model_type else False
    whole_im = True if 'whole' in model_type else False
    height, width = config.height, config.width
    xy_sz = height*width if config.place_code else 2
    sigmoid = False if config.use_loss == 'num' else True
    mod_args = {'h_size': config.h_size, 'act': config.act,
                'detach': config.detach, 'format':config.shape_input,
                'n_classes':n_classes, 'dropout': drop, 'grid': config.grid,
                'n_shapes':n_shapes, 'ventral':ventral, 'train_on':config.train_on,
                'finetune': finetune, 'device':device, 'sort':config.sort,
                'no_pretrain': config.no_pretrain, 'whole':whole_im,
                'n_glimpses': config.n_glimpses, 'xy_sz':xy_sz, 'mult':config.mult, 
                'pass_penult':config.pass_penult, 'sigmoid':sigmoid,
                'task_type': getattr(config, 'task_type', 'count'),
                'map_classes': getattr(config, 'map_shape_count', None),
                'head': config.head, 'min_num': config.min_num, 'max_num': config.max_num,
                'count_mode': config.count_mode,
                'map_head_type': getattr(config, 'map_head_type', 'joint'),
                'what_divisive_norm': getattr(config, 'what_divisive_norm', 'none'),
                'what_divisive_sigma': getattr(config, 'what_divisive_sigma', 1.0),
                'what_divisive_eps': getattr(config, 'what_divisive_eps', 1e-6),
                'rnn_type': getattr(config, 'rnn_type', 'vanilla'),
                'use_layernorm': getattr(config, 'use_layernorm', False),
                'small_model_encoder': getattr(config, 'small_model_encoder', False),
                'trim_what_input': getattr(config, 'trim_what_input', False),
                'xy_preencode_size': getattr(config, 'xy_preencode_size', 64),
                'joint_hidden_size': getattr(config, 'joint_hidden_size', 256),
                'symbolic_target_format': getattr(config, 'symbolic_target_format', 'flat'),
                }
    if 'par' in model_type:# == 'rnn_classifier_par':
        # Model with two parallel streams at the level of the map. Only one
        # stream is optimized to match the map. The other of the same size
        # is free, only influenced by the num loss.
        mod_args['parallel'] = True
    hidden_size = mod_args['h_size']
    #output_size = mod_args['n_classes'] #+ 1
    output_size = getattr(config, 'rel_output_size', max_num - config.min_num + 1)
    shape_format = mod_args['format']
    train_on = mod_args['train_on']
    grid = mod_args['grid']
    n_shapes = mod_args['n_shapes']
    head = mod_args['head']
    # grid_to_im_shape = {3:[27, 24], 6:[48, 42], 9:[69, 60]}
    # height, width = grid_to_im_shape[grid]
    map_size = grid**2
    
    if 'onehot' in shape_format:
        sh_sz = n_shapes
    elif 'symbolic' in shape_format:
        sh_sz = n_shapes#20#25
        if config.sort and config.same:
            sh_sz = 2
        else:
            sh_sz = n_shapes#20#25
        if getattr(config, 'symbolic_target_format', 'flat') == 'multifield':
            n_fields = multifield_coverage.n_fields(multifield_coverage.glimpse_config({'type': 'multifield'}))
            sh_sz = n_fields * sh_sz
    elif 'pixel' in shape_format:
        sh_sz = 2 if '+' in shape_format else 1
    else:
        sh_sz = width * height
    if '2channel' in shape_format:
        sh_sz *= 2
    in_sz = xy_sz if train_on=='xy' else sh_sz if train_on =='shape' else sh_sz + xy_sz

    # Initialize the selected model class
    if 'ventral' in model_type:
        model = PretrainedVentral(sh_sz, hidden_size, map_size, output_size, **mod_args).to(device)
    elif 'mlp' in model_type:
        in_size = height * width
        model = FeedForward(in_size, hidden_size, map_size, output_size, **mod_args).to(device)
    elif 'rnn_classifier' in model_type:
        if '2stream' in model_type:
            model = RNNClassifier2stream(sh_sz, hidden_size, map_size, output_size, **mod_args).to(device)
        else:
            print(f"Model type '{model_type}' matches 'rnn_classifier' but not a known variant (e.g. 'rnn_classifier2stream'). Exiting")
            exit()
    elif model_type == 'recurrent_control':
        in_sz = height * width
        model = RNNClassifier2stream(in_sz, hidden_size, map_size, output_size, **mod_args).to(device)
    elif 'cnn' in model_type:
        dropout = mod_args['dropout']
        if model_type == 'bigcnn':
            mod_args['big'] = True
            model = ConvNet(width, height, map_size, output_size, **mod_args).to(device)
        else:
            model = ConvNet(width, height, map_size, output_size, **mod_args).to(device)
    else:
        print(f'Model type {model_type} not implemented. Exiting')
        exit()
    # if small_weights:
    #     model.init_small()  # not implemented yet
    print('Params to learn:')
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"\t {name} {param.shape}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total number of trainable model params: {total_params}')

    def count_parameters(model):
        table = PrettyTable(["Modules", "Parameters"])
        total_params = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad: continue
            params = parameter.numel()
            table.add_row([name, params])
            total_params+=params
        print(table)
        print(f"Total Trainable Params: {total_params}")
        return total_params

    count_parameters(model)
    return model


class FeedForward(nn.Module):
    def __init__(self, in_size, hidden_size, map_size, output_size, **kwargs):
        super().__init__()
        self.output_size = output_size
        drop = kwargs['dropout'] if 'dropout' in kwargs.keys() else 0
        self.sig = kwargs['sigmoid']
        self.layer1 = nn.Linear(in_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.layer4 = nn.Linear(hidden_size, hidden_size)
        self.layer5 = nn.Linear(hidden_size, map_size)
        self.layer6 = nn.Linear(map_size, output_size)
        self.drop_layer = nn.Dropout(p=drop)
        self.LReLU = nn.LeakyReLU(0.1)
        self.Sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.LReLU(self.layer1(x))
        x = self.LReLU(self.layer2(x))
        x = self.LReLU(self.layer3(x))
        x = self.LReLU(self.layer4(x))
        x = self.drop_layer(x)
        map = self.layer5(x) # want to return the map without any nonlinearity applied because that is what BCEWithLogitsLoss is expecting
        if self.sig:
            map_to_pass_on = self.Sigmoid(map) # Only apply sigmoid if the map loss is being optimised, otherwise it makes learning less stable for no reason, at least in RNNs. Maybe less so here.
        else:
            map_to_pass_on = self.LReLU(map)
        out = self.layer6(map)
        return out, map, x


class PretrainedVentral(nn.Module):
    """Used for the distractor task. Has the main dual-stream module as rnn."""
    def __init__(self, pix_size, hidden_size, map_size, output_size, **kwargs):
        super().__init__()
        self.output_size = output_size
        self.train_on = kwargs['train_on']
        ventral_file = kwargs['ventral']
        self.whole_im = kwargs['whole']
        self.gate = kwargs['gate'] if 'gate' in kwargs.keys() else False
        self.ce = True if 'loss-ce' in ventral_file else False
        self.finetune = kwargs['finetune']
        self.sort = kwargs['sort']
        self.pass_penult =  kwargs['pass_penult']
        no_pretrain = kwargs['no_pretrain']
        penult_size = 10#8
        # Real width of self.ventral's final classification layer (fc3/out) when NOT passing the
        # penultimate layer -- e.g. 8 for our multiclass BCDEFGHJ checkpoints. Falls back to 2 (the
        # legacy binary target-vs-distractor width) if map_classes isn't set.
        self.n_shape_classes = kwargs.get('map_classes', None) or 2
        self.xy_size = kwargs['xy_sz'] if 'xy_sz' in kwargs.keys() else 2

        if self.train_on == 'xy':
            shape_rep_len = 0
        elif self.pass_penult:
            shape_rep_len = penult_size
        else:
            shape_rep_len = self.n_shape_classes
            
        if self.finetune:
            drop = 0.4
        else:
            drop = 0
        ventral_output_size = 2
        # output_size = 6
        if 'mlp' in ventral_file :#or 'logpolar' in ventral_file:
            layer_width = 1024
            # self.ventral = vmod.MLP(pix_size, 1024, 3, ventral_output_size, drop=drop)
            self.ventral = vmod.BasicMLP(pix_size, layer_width, penult_size, ventral_output_size, drop=drop)
            self.cnn = False
        elif 'cnn' in ventral_file:
            self.cnn = True
            if self.whole_im or 'logpolar' in ventral_file:
                self.width = 42; self.height = 48
            else:
                self.width = 6; self.height = 6
            self.ventral = vmod.ConvNet(self.width, self.height, penult_size, ventral_output_size, dropout=drop)
        if not no_pretrain:
            print('Loading saved ventral model parameters...')
            map_location = torch.device('cpu')
            # weights_only=False: these are whole-model pickles (torch.load must return a
            # ventral_models.ConvNet object, not a state_dict), and PyTorch >=2.6 changed the
            # default to weights_only=True, which refuses to unpickle arbitrary classes like
            # ventral_models.ConvNet unless explicitly told the source is trusted (it is -- we
            # created these checkpoints ourselves). Harmless on older PyTorch, where this was
            # already the default.
            try:  # Try loading the whole model first, this is the way to go in case we make changes to the ventral model
                self.ventral = torch.load(ventral_file, map_location=map_location, weights_only=False)
                if hasattr(self.ventral, 'penult_size'):
                    assert self.ventral.penult_size == penult_size
            except:  # Otherwise just load the state variables. Assumes the same architecture as initialized above.
                state_dict = torch.load(ventral_file, map_location=map_location, weights_only=False)
                self.ventral.load_state_dict(state_dict)

        self.rnn = RNNClassifier2stream(shape_rep_len, hidden_size, map_size, output_size, **kwargs)
        self.n_classes = self.rnn.n_classes
        self.map_classes = getattr(self.rnn, 'map_classes', None)
        self.initHidden = self.rnn.initHidden
        self.Softmax = nn.Softmax(dim=1)

    def forward(self, x, hidden):
        if self.train_on == 'shape':
            pix = x
        elif self.train_on == 'xy':
            xy = x
        else:
            xy = x[:, :self.xy_size]  # xy coords are first two input features normally, unless place code
            pix = x[:, self.xy_size:]
        if self.cnn and not self.whole_im and self.train_on != 'xy':
            n, p = pix.shape
            pix = pix.view(n, 1, self.height, self.width) # REALLY IMPORTANT THAT THIS IS CORRECT, won't throw error when wrong
        if self.train_on != 'xy':
            if not self.finetune:
                with torch.no_grad():
                    shape_pred, penult_ven = self.ventral(pix) # for BCE experiment
                    if self.pass_penult:
                        shape_rep = penult_ven.detach().clone()
                    else:
                        shape_rep = shape_pred[:, :self.n_shape_classes].detach().clone()
                        if self.ce:
                            shape_rep = self.Softmax(shape_rep)

            else:
                shape_pred, penult_ven = self.ventral(pix)
                if self.pass_penult:
                    shape_rep = penult_ven
                else:
                    shape_rep = shape_pred[:, :self.n_shape_classes]
                    if self.ce:
                            shape_rep = self.Softmax(shape_rep)

            if self.train_on == 'both':
                x = torch.cat((xy, shape_rep), dim=1)
            elif self.train_on == 'shape':
                x = shape_rep
        elif self.train_on == 'xy':
            x = xy
            shape_pred = None
        
        num, pix, map_, hidden, premap, penult, per_shape_scores  = self.rnn(x, hidden)
        return num, shape_pred, map_, hidden, premap, penult, per_shape_scores 

class DivisiveNorm(nn.Module):
    """Divisive normalization on the raw content ('what') stream, applied
    before it enters its embedding layer.

    Per-example evidence is divided by a semi-saturation constant plus the
    total evidence across shapes (`sigma + sum(x)`), so the representation's
    scale doesn't grow with how many shapes have non-zero evidence (e.g. with
    larger K in curriculum-mode scenes). `mode='fixed'` keeps sigma constant;
    `mode='learned'` makes it a trainable scalar.
    """
    def __init__(self, mode='fixed', sigma=1.0, eps=1e-6):
        super().__init__()
        if mode not in ('fixed', 'learned'):
            raise ValueError(f"DivisiveNorm mode must be 'fixed' or 'learned', got {mode!r}")
        self.mode = mode
        self.eps = eps
        if mode == 'learned':
            self.sigma = nn.Parameter(torch.tensor(float(sigma)))
        else:
            self.register_buffer('sigma', torch.tensor(float(sigma)))

    def forward(self, x):
        sigma = self.sigma.clamp(min=self.eps) if self.mode == 'learned' else self.sigma
        denom = (sigma + x.sum(dim=-1, keepdim=True)).clamp(min=self.eps)
        return x / denom


class MapHead(nn.Module):
    """Primary map-prediction head: hidden state -> slot-wise (S+1)-way logits.

    """
    def __init__(self, hidden_dim, n_classes, n_slots):
        super().__init__()
        self.n_classes = n_classes
        self.n_slots = n_slots
        self.map_gen = nn.Linear(hidden_dim, n_classes * n_slots)

    def forward(self, h):
        B = h.size(0)
        return self.map_gen(h).view(B, self.n_classes, self.n_slots)


class PresenceMapHead(nn.Module):
    """Presence-gated map-prediction head: hidden state -> per-slot presence logit (channel 0)
    plus per-slot, per-shape value logits (channels 1..n_classes-1) -- predicted by two separate
    linear projections, trained with separate losses (BCE for presence, CE for value masked to
    present slots) in trainers.py's _presence_map_loss_and_f1, rather than MapHead's single joint
    (n_classes)-way softmax per slot. Value logits are additively shifted by a learned,
    zero-initialized per-(value, slot) gain scaled by the raw presence logit (presence_gain),
    coupling the two instead of leaving them fully independent -- matching the reference
    architecture's map_parts (presence and value are never predicted in total isolation there).

    Output shape matches MapHead's [B, n_classes, n_slots] exactly, so the surrounding model code
    (forward()'s map_/penult construction, trainers.py's call-site unpacking) doesn't need to
    change -- only the loss function's interpretation of channel 0 differs (a standalone presence
    logit here, instead of one option among n_classes in a joint softmax).
    """
    def __init__(self, hidden_dim, n_classes, n_slots):
        super().__init__()
        self.n_classes = n_classes  # n_classes = n_real_shapes + 1 (channel 0 reserved for presence)
        self.n_slots = n_slots
        n_real = n_classes - 1
        self.presence_gen = nn.Linear(hidden_dim, n_slots)
        self.value_gen = nn.Linear(hidden_dim, n_real * n_slots)
        self.presence_gain = nn.Parameter(torch.zeros(n_real, n_slots))

    def forward(self, h):
        B = h.size(0)
        presence = self.presence_gen(h).view(B, 1, self.n_slots)
        value = self.value_gen(h).view(B, self.n_classes - 1, self.n_slots)
        value = value + self.presence_gain[None] * presence
        return torch.cat((presence, value), dim=1)


def _build_mlp(in_size, hidden_sizes):
    """Stacked Linear+ReLU, kaiming-relu-tuned init + zero bias per layer."""
    layers = []
    width = in_size
    for out_size in hidden_sizes:
        lin = nn.Linear(width, out_size)
        nn.init.kaiming_uniform_(lin.weight, a=0.0, nonlinearity='relu')
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ReLU()]
        width = out_size
    return nn.Sequential(*layers), width


class CountRegressionFromMapHead(nn.Module):
    """Total-count regression head (`total_reg`). Reads a (B, n_classes, n_slots)
    map tensor -- oracle one-hot or predicted map_logits; the caller decides
    whether to .detach() first (not done here), so this same class works for
    posthoc evaluation now and end-to-end training later without changes."""
    def __init__(self, n_classes, n_slots, hidden=(512, 256, 128), absence_class=0):
        super().__init__()
        self.absence_class = absence_class
        self._shape_idx = [c for c in range(n_classes) if c != absence_class]
        in_size = len(self._shape_idx) * n_slots
        self.trunk, trunk_out = _build_mlp(in_size, hidden)
        self.out = nn.Linear(trunk_out, 1)

    def forward(self, map_tensor):
        x = map_tensor[:, self._shape_idx, :].reshape(map_tensor.shape[0], -1)
        return self.out(self.trunk(x)).squeeze(-1)


class CountEachFromMapHead(nn.Module):
    """Per-shape count regression head (`each_reg`), same convention as
    CountRegressionFromMapHead."""
    def __init__(self, n_classes, n_slots, hidden=(512, 256, 128), absence_class=0):
        super().__init__()
        self.absence_class = absence_class
        self._shape_idx = [c for c in range(n_classes) if c != absence_class]
        in_size = len(self._shape_idx) * n_slots
        self.trunk, trunk_out = _build_mlp(in_size, hidden)
        self.out = nn.Linear(trunk_out, len(self._shape_idx))

    def forward(self, map_tensor):
        x = map_tensor[:, self._shape_idx, :].reshape(map_tensor.shape[0], -1)
        return self.out(self.trunk(x))


class SetTransformerScalarHead(nn.Module):
    """Permutation-invariant scalar regression over a set of per-element features.

    Ported from the small model's SetTransformerScalarHead (runners/run_count_head_diagnostic.py):
    a shared `phi` MLP embeds each set element independently, stacked single-head
    self-attention blocks let elements attend to each other (needed for relational
    targets like "smallest nonzero count" that a plain sum-pooled Deep-Sets head
    cannot represent), the attended embeddings are sum-pooled over the set, and a
    `rho` MLP maps the pooled representation to the scalar output.
    """
    def __init__(self, phi=(64, 32), attention=(16,), rho=(), n_heads=1, per_element_dim=1, output_dim=1):
        super().__init__()
        if not attention:
            raise ValueError("SetTransformerScalarHead requires a non-empty attention spec")
        embed_dim = phi[-1] if phi else attention[0]
        if phi:
            self.phi, _ = _build_mlp(per_element_dim, phi)
        else:
            if embed_dim != per_element_dim:
                raise ValueError("phi must be non-empty unless attention width equals per_element_dim")
            self.phi = nn.Identity()

        self.attn_proj = nn.ModuleList()
        self.attn_blocks = nn.ModuleList()
        d = embed_dim
        for width in attention:
            self.attn_proj.append(nn.Linear(d, width) if d != width else None)
            self.attn_blocks.append(nn.MultiheadAttention(embed_dim=width, num_heads=n_heads, batch_first=True))
            d = width
        self.pooled_dim = d

        self.rho_trunk, rho_out = _build_mlp(d, rho)
        self.rho_out = nn.Linear(rho_out, output_dim)

    def _pool(self, x):
        """x: (B, set_size, per_element_dim) -> pooled (B, pooled_dim), before rho."""
        h = self.phi(x)
        for proj, attn in zip(self.attn_proj, self.attn_blocks):
            if proj is not None:
                h = proj(h)
            attn_out, _ = attn(h, h, h, need_weights=False)
            h = torch.relu(h + attn_out)
        return h.sum(dim=1)

    def rho(self, pooled):
        return self.rho_out(self.rho_trunk(pooled))

    def forward(self, x):
        return self.rho(self._pool(x))


class CountMinMaxFromMapHead(nn.Module):
    """Permutation-invariant min/max count head (`min_reg`/`max_reg`), matching the
    small model's ShapeSetReadoutHead with head_type='set_transformer' (the only
    variant it actually uses for min/max -- see task_defaults.py's
    _COUNT_SET_TRANSFORMER). Each of the non-absence shape classes is one set
    element; its feature is that shape's full distribution across all map slots
    (per_element_dim=n_slots), so the head learns the counting/argmin-argmax logic
    directly from the per-slot map rather than from a hand-computed count-each
    intermediate. Absence is excluded by index rather than always-last, since this
    pipeline encodes absence as class 0, not the last class (see loaders.py)."""
    def __init__(self, n_classes, n_slots, phi=(64, 32), attention=(16,), rho=(), n_heads=1, absence_class=0):
        super().__init__()
        self.absence_class = absence_class
        self._shape_idx = [c for c in range(n_classes) if c != absence_class]
        self.set_transformer = SetTransformerScalarHead(
            phi=phi, attention=attention, rho=rho, n_heads=n_heads,
            per_element_dim=n_slots, output_dim=1,
        )

    def forward(self, map_tensor):
        x = map_tensor[:, self._shape_idx, :]  # (B, n_shapes, n_slots) -- shapes are the set elements
        return self.set_transformer(x).squeeze(-1)


class CountingHead(nn.Module):
    def __init__(self, hidden_dim, map_dim, n_shapes, n_counts, mode='total'):
        super().__init__()
        self.map_dim  = map_dim
        self.n_shapes = n_shapes
        self.mode     = mode
        self.n_counts = n_counts

        # Generate per-shape map logits from hidden state: [B, S*M]
        self.map_gen  = nn.Linear(hidden_dim, map_dim * n_shapes)

        # Pool a single score from each shape's map (pure linear sum across cells)
        # self.map_pool = nn.Linear(map_dim, 1, bias=False)

        self.total_fc = None
        if mode == 'total':
            assert self.n_counts is not None and self.n_counts > 1, "Need K+1 classes for CE."
            self.total_fc = nn.Linear(map_dim * n_shapes, self.n_counts, bias=True)
        else:
            print("Using per-shape counting head.")
            # Per-shape counting head: each shape's map -> its own K+1 logits
            self.per_shape_fc = nn.Linear(map_dim, self.n_counts, bias=True)
            self.total_fc = None

    def forward(self, h):  # h: [B, hidden_dim]
        B = h.size(0)

        # ----- Per-shape maps (logits for BCE): [B, S, M]
        maps_flat = self.map_gen(h)                         # [B, n_shapes*map_dim]
        per_shape_maps = maps_flat.view(B, self.n_shapes, self.map_dim)  # [B, S, M]

        # ----- Per-shape count logits: [B, S, K+1]
        if self.mode == 'total':
            # total_logits = self.total_fc(per_shape_scores)  # [B, 1]
            #joint_map = per_shape_maps.sum(dim=1)                       # [B, M]
            total_logits = self.total_fc(maps_flat)
            return per_shape_maps, maps_flat, total_logits
            # return per_shape_maps, per_shape_scores, total_logits
        else:
            print("Computing per-shape count logits.")
            per_shape_logits = self.per_shape_fc(
                per_shape_maps.view(B * self.n_shapes, self.map_dim)
            ).view(B, self.n_shapes, self.n_counts)
            return per_shape_maps, None, per_shape_logits
        

class RNNClassifier2stream(nn.Module):
    """Main dual-stream network. 
    
    Used for simple counting as is and as part of PretrainVentral for the
    distractor task.
    Final "number head" produces logits depending on `head`:
        - head='relational' : logits over relational classes (e.g., min/max label space)
        - head='counting'   : per-shape logits over counts 0..K (multi-task classification)
    
    """
    def __init__(self, pix_size, hidden_size, map_size, output_size, **kwargs):
        super().__init__()
        self.train_on = kwargs['train_on']
        self.output_size = output_size
        self.n_shapes = kwargs['n_shapes'] if 'n_shapes' in kwargs.keys() else 9
        # Divisive normalization needs the content stream's per-FIELD width (below), which is
        # this same n_shapes value -- captured here before self.n_shapes gets repurposed further
        # down to the map head's output class count (self.map_classes + 1), a different number.
        self.multifield_active = kwargs.get('symbolic_target_format', 'flat') == 'multifield'
        self.mf_input_n_values = self.n_shapes
        self.mf_n_fields = (
            multifield_coverage.n_fields(multifield_coverage.glimpse_config({'type': 'multifield'}))
            if self.multifield_active else 1
        )
        self.act = kwargs['act'] if 'act' in kwargs.keys() else None
        self.detach = kwargs['detach'] if 'detach' in kwargs.keys() else False
        drop = kwargs['dropout'] if 'dropout' in kwargs.keys() else 0
        self.par = kwargs['parallel'] if 'parallel' in kwargs.keys() else False
        self.xy_size = kwargs['xy_sz'] if 'xy_sz' in kwargs.keys() else 2
        self.mult = kwargs['mult'] if 'mult' in kwargs.keys() else False
        self.sig = kwargs['sigmoid'] if 'sigmoid' in kwargs.keys() else False
        self.grid = kwargs['grid'] if 'grid' in kwargs.keys() else 3
        self.task_type = kwargs['task_type'] if 'task_type' in kwargs.keys() else 'count'
        self.n_classes = kwargs['n_classes'] if 'n_classes' in kwargs.keys() else output_size
        self.map_classes = kwargs['map_classes'] if 'map_classes' in kwargs.keys() else None
        self.min_num = kwargs['min_num'] if 'min_num' in kwargs.keys() else None
        self.max_num = kwargs['max_num'] if 'max_num' in kwargs.keys() else None
        self.map_size = map_size

        # Counting mode: 'total' or 'per_shape'
        self.count_mode = kwargs['count_mode'] if 'count_mode' in kwargs.keys() else 'total'

        self.head = kwargs['head'] if 'head' in kwargs.keys() else None         # 'relational' | 'counting' | 'map'
        self.map_head_type = kwargs.get('map_head_type', 'joint')  # 'joint' | 'presence' -- only used when head=='map'
        if self.map_head_type not in ('joint', 'presence'):
            raise ValueError(f"map_head_type must be 'joint' or 'presence', got {self.map_head_type!r}")
        self.rnn_type = kwargs.get('rnn_type', 'vanilla')
        if self.rnn_type not in ('vanilla', 'gru', 'gru_postnorm', 'lstm'):
            raise ValueError(f"rnn_type must be one of 'vanilla', 'gru', 'gru_postnorm', 'lstm', got {self.rnn_type!r}")
        self.use_layernorm = kwargs.get('use_layernorm', False)
        self.small_model_encoder = kwargs.get('small_model_encoder', False)
        self.xy_preencode_size = kwargs.get('xy_preencode_size', 64)
        # If True, the "what" content vector fed to the joint encoder is trimmed to just the
        # n_shapes-1 real shape classes (indices 1..n_shapes-1 -- index 0 and anything beyond
        # n_shapes-1 are always exactly zero, since class 0 is reserved for absence and is never
        # assigned to a real object). Default False preserves the legacy behavior of feeding the
        # full, mostly-dead-padded pix_size-wide vector (e.g. 25 dims when only 8 are ever live).
        # The small model's content stream has no such padding (content_size == real class count).
        self.trim_what_input = kwargs.get('trim_what_input', False)
        # Divisive normalization on the raw content ('what') stream, applied
        # before its embedding into the RNN input. 'none' disables it entirely.
        what_divisive_norm = kwargs.get('what_divisive_norm', 'none')
        if what_divisive_norm not in ('none', 'fixed', 'learned', 'layernorm'):
            raise ValueError(f"what_divisive_norm must be one of 'none', 'fixed', 'learned', 'layernorm', got {what_divisive_norm!r}")
        self.content_norm = None
        if what_divisive_norm == 'layernorm':
            # Per-example mean/std normalization (with a learned affine rescale) over the content
            # stream's own pix_size features, applied at the same insertion point as DivisiveNorm
            # (before trimming/embedding). Unlike DivisiveNorm's single scalar rescale (x / (sigma +
            # sum(x))), this corrects per-dimension mean AND std shifts independently, which is what
            # cnn_glimpse_diagnostic.py measured actually differs between in-range and OOD-N fc2
            # vectors -- a scalar rescale can't fix a per-dimension shift, this can.
            self.content_norm = nn.LayerNorm(pix_size)
        elif what_divisive_norm != 'none':
            self.content_norm = DivisiveNorm(
                mode=what_divisive_norm,
                sigma=kwargs.get('what_divisive_sigma', 1.0),
                eps=kwargs.get('what_divisive_eps', 1e-6),
            )
        self.count_K = self.max_num

        self.n_shapes = self.map_classes + 1  
        if self.task_type == 'min':
            self.output_size = int(self.max_num//2) 
        elif self.head == 'counting' and self.count_mode == 'total':
            self.output_size = int(self.max_num - self.min_num) + 1
            # print(self.output_size)
        elif self.head == 'counting' and self.count_mode == 'per_shape':
            self.output_size = int(self.count_K) + 1
            #print('Per-shape counting with n_shapes:', self.n_shapes, 'and count_K:', self.count_K)

        if self.mult:
            embedding_size = 64
        elif self.small_model_encoder and self.train_on == 'both':
            self.xy_preencoder = nn.Linear(self.xy_size, self.xy_preencode_size)
            joint_widths = kwargs.get('joint_hidden_size', None)
            self.joint_hidden_size = list(joint_widths) if joint_widths is not None else [256, hidden_size]
            self.joint_layers = nn.ModuleList()
            if self.trim_what_input:
                effective_pix_size = self.mf_n_fields * self.map_classes if self.multifield_active else self.n_shapes - 1
            else:
                effective_pix_size = pix_size
            in_width = effective_pix_size + self.xy_preencode_size
            for out_width in self.joint_hidden_size:
                self.joint_layers.append(nn.Linear(in_width, out_width))
                in_width = out_width
            embedding_size = in_width  # last fusion layer's width -- decoupled from hidden_size
            for layer in [self.xy_preencoder] + list(self.joint_layers):
                nn.init.kaiming_uniform_(layer.weight, a=0.0, nonlinearity='relu')
                nn.init.zeros_(layer.bias)
        else:
            embedding_size = hidden_size
            self.pix_embedding = nn.Linear(pix_size, embedding_size//2)
            self.xy_embedding = nn.Linear(self.xy_size, embedding_size//2)
        if self.small_model_encoder and self.train_on == 'both':
            pass  # fully encoded by xy_preencoder/joint_layers in forward(); no joint_embedding needed
        elif self.train_on == 'both':
            if self.mult:
                self.joint_embedding = nn.Linear(self.xy_size*pix_size, embedding_size)
            else:
                # pix_embedding + xy_embedding are each embedding_size//2 wide; for odd
                # embedding_size their concatenation is one short of embedding_size itself.
                self.joint_embedding = nn.Linear(2 * (embedding_size // 2), embedding_size)
        else:
            self.joint_embedding = nn.Linear(embedding_size//2, embedding_size)

        print(f'RNNClassifier2stream: train_on {self.train_on}, mult {self.mult}, embedding_size {embedding_size}, pix_size {pix_size}, xy_size {self.xy_size}')

        if self.rnn_type == 'gru':
            self.rnn = GRU(embedding_size, hidden_size, hidden_size, self.act, use_layernorm=self.use_layernorm)
        elif self.rnn_type == 'gru_postnorm':
            self.rnn = GRUPostNorm(embedding_size, hidden_size, hidden_size, self.act, use_layernorm=self.use_layernorm)
        elif self.rnn_type == 'lstm':
            self.rnn = LSTM(embedding_size, hidden_size, hidden_size, self.act, use_layernorm=self.use_layernorm)
        else:
            self.rnn = RNN(embedding_size, hidden_size, hidden_size, self.act, use_layernorm=self.use_layernorm)
        self.drop_layer = nn.Dropout(p=drop)

        # === Number head(s) ===
        if self.head == 'relational':
            self.map_readout = nn.Linear(hidden_size, map_size)

            #Penultimate (what feeds number head)
            penult_dim = map_size * (2 if self.par else 1)
            if self.par:
                self.notmap = nn.Linear(hidden_size, map_size)
            #logits over min/max classes
            self.num_readout = nn.Linear(penult_dim, self.n_classes, bias=False)
        elif self.head == 'counting':
            # print('Count Mode:', self.count_mode)
            # print('Counting head with n_shapes:', self.n_shapes, 'and output_size:', self.output_size)
            self.count_head = CountingHead(
                hidden_dim=hidden_size,
                map_dim=self.map_size,
                n_shapes=self.n_shapes, 
                n_counts=self.output_size, 
                mode=self.count_mode
            )
        elif self.head == 'map':
            if self.map_head_type == 'presence':
                self.map_head = PresenceMapHead(hidden_dim=hidden_size, n_classes=self.n_shapes, n_slots=self.map_size)
            else:
                self.map_head = MapHead(hidden_dim=hidden_size, n_classes=self.n_shapes, n_slots=self.map_size)

        # elif self.head == 'counting':
        #     # logits over counts 0..K for each of n_shapes → total units n_shapes*(K+1)
        #     #print("n_shapes",self.n_shapes)
        #     #print("count_K",self.count_K)
        #     out_units = self.n_shapes * (int(self.count_K) + 1)
        #     #print(out_units)
        #     self.num_readout = nn.Linear(penult_dim, out_units, bias=False)
        else:
            raise ValueError(f"Unknown head: {self.head}")

        self.initHidden = self.rnn.initHidden
        self.sigmoid = nn.Sigmoid()
        self.LReLU = nn.LeakyReLU(0.1)

    def _apply_content_norm(self, pix):
        """DivisiveNorm on multifield input must normalize each of the mf_n_fields receptive
        fields independently (x / (sigma + sum of ITS OWN mf_input_n_values shape channels)),
        not sum across every field at once -- otherwise one field's evidence magnitude depends
        on total evidence everywhere else in the scene, a scene-density-dependent confound the
        reference architecture's own per-field normalization avoids. LayerNorm (a different,
        this-project-only ablation, not part of the reference) keeps its original whole-vector
        behavior -- its learned affine parameters are sized for the full pix_size, not a field."""
        if self.content_norm is None:
            return pix
        if self.multifield_active and isinstance(self.content_norm, DivisiveNorm):
            B = pix.shape[0]
            return self.content_norm(pix.view(B, self.mf_n_fields, self.mf_input_n_values)).reshape(B, -1)
        return self.content_norm(pix)

    def forward(self, x, hidden):
        # ----- Stream selection & fusion -----
        if self.train_on == 'both':
            xy = x[:, :self.xy_size]
            pix = x[:, self.xy_size:]
            if self.content_norm is not None:
                pix = self._apply_content_norm(pix)

            if self.small_model_encoder:
                if self.trim_what_input:
                    # Real shape classes are {1..map_classes-1, map_classes+1} -- index map_classes
                    # itself is always unused (a gap in the raw class-ID scheme), so a contiguous
                    # 1:map_classes+1 slice keeps that dead channel and drops the real one after it.
                    real_idx = torch.tensor(
                        list(range(1, self.map_classes)) + [self.map_classes + 1], device=pix.device
                    )
                    if self.multifield_active:
                        B = pix.size(0)
                        pix = pix.view(B, self.mf_n_fields, self.mf_input_n_values)[:, :, real_idx]
                        pix = pix.reshape(B, -1)
                    else:
                        pix = pix[:, real_idx]
                xy_enc = torch.relu(self.xy_preencoder(xy))
                combined = torch.cat((pix, xy_enc), dim=-1)
                for layer in self.joint_layers:
                    combined = torch.relu(layer(combined))
            elif not self.mult:
                xy = self.LReLU(self.xy_embedding(xy))
                pix = self.LReLU(self.pix_embedding(pix))
                combined = torch.cat((xy, pix), dim=-1)
            else:
                combined = torch.einsum('ij,ik->ijk', xy, pix).reshape(-1, xy.shape[1]*pix.shape[1])
        elif self.train_on == 'xy':
            xy = x
            xy = self.LReLU(self.xy_embedding(xy))
            combined = xy
            pix = torch.zeros_like(xy)
        elif self.train_on == 'shape':
            pix = x
            if self.content_norm is not None:
                pix = self._apply_content_norm(pix)
            pix = self.LReLU(self.pix_embedding(pix))
            combined = pix

        # ----- Joint projection → RNN → dropout -----
        if self.small_model_encoder and self.train_on == 'both':
            x = combined  # already fully encoded by xy_preencoder/joint_layers above
        else:
            x = self.LReLU(self.joint_embedding(combined))
        x, hidden = self.rnn(x, hidden)
        x = self.drop_layer(x)

        # # Map path
        # map_ = self.map_readout(x)
        # # If not including the map loss term in the optimized objective function, this sigmoid is unncessary and 
        # # contributes to vanishing gradients. Therefore, when use_loss == num, replace with LReLu.
        # if self.sig:
        #     sig = self.sigmoid(map_)
        # else:
        #     sig = self.LReLU(map_)
        # if self.detach:
        #     map_to_pass_on = torch.round(sig.detach()).clone()
        # else:
        #     map_to_pass_on = sig

        # # penult = self.LReLU(self.after_map(map_to_pass_on))
        # # function fom map to number should be linear so best to omit notlinearity, although because you allready applied sigmoid, lrelu wouldn't do anything anyway
        # # penult = self.after_map(map_to_pass_on) # this extra layer probably isn't helping with anything and just increases the number of params
        # if self.par:
        #     # Two parallel layers, one to be a map, the other not
        #     notmap = self.notmap(x)
        #     penult = torch.cat((map_to_pass_on, notmap), dim=1)
        # else:
        #     penult = map_to_pass_on

        # # Number head forward
        # num_logits_flat = self.num_readout(penult)  # (B, out_units)

        # ---- head forward ----
        if self.head == 'relational':
            # Single flattened map for relational path
            map_ = self.map_readout(x)  # [B, map_size]
            sig = self.sigmoid(map_) if self.sig else self.LReLU(map_)
            map_to_pass_on = torch.round(sig.detach()).clone() if self.detach else sig

            if self.par:
                notmap = self.notmap(x)
                penult = torch.cat((map_to_pass_on, notmap), dim=1)
            else:
                penult = map_to_pass_on

            num_logits_flat = self.num_readout(penult)  # (B, out_units)
            num = num_logits_flat
            per_shape_scores = None

            return num, pix, map_, hidden, x, penult, per_shape_scores

        if self.head == 'map':
            # Pure map objective: no downstream count/relational readout.
            map_ = self.map_head(x)          # [B, n_classes, n_slots]
            penult = map_.reshape(x.size(0), -1)
            return None, pix, map_, hidden, x, penult, None

        # if self.head == 'relational':
        #     num = num_logits_flat

        # else:
            # # Reshape long vector → (B, n_shapes, K+1) so each shape has its own (K+1)-way logits.
            # B = num_logits_flat.size(0)
            # K1 = int(self.count_K) + 1
            # num = num_logits_flat.view(B, self.n_shapes, K1)
            # #print("num", num.shape)
        
        else:
            # Counting path: generate per-shape maps inside the head
            per_shape_maps, per_shape_scores, num = self.count_head(x)  # maps: [B,S,M]
            B = x.size(0)
            map_   = per_shape_maps                     # for BCEWithLogitsLoss (raw logits)
            #print("per_shape_maps", per_shape_maps.shape)
            penult = per_shape_maps.view(B, -1)         # flattened per-shape maps 

            return num, pix, map_, hidden, x, penult, per_shape_scores



        # return num, pix, map_, hidden, x, penult
