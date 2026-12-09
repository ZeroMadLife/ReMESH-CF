import argparse
import sys

argv = sys.argv
dataset = argv[1]


def acm_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="acm")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--exp_num', type=int, default=3, help='Number of experiments to run (reduced for faster testing, original: 10)')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension (matching 0.88 performance)')
    parser.add_argument('--nb_epochs', type=int, default=1000, help='Number of training epochs (matching 0.88 performance)')
    parser.add_argument('--gnn_branch_layer_num', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=512)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=35, help='Early stopping patience (matching 0.88 performance)')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate (matching 0.88 performance)')
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.7, help='Temperature parameter (matching 0.88 performance)')
    parser.add_argument('--lam', type=float, default=0.4, help='Lambda for contrastive loss (from GC-HGNN)')
    parser.add_argument('--feat_drop', type=float, default=0.2, help='Feature dropout (matching GC-HGNN and 0.88)')
    # Loss function parameters (Reverted to 0.88 parameters - GC-HGNN does NOT use hard negative)
    parser.add_argument('--alpha', type=float, default=0.5, help='Weight for generative regularization loss (reverted to 0.88 value)')
    parser.add_argument('--beta', type=float, default=0.1, help='Weight for intra-view contrastive loss (reverted to 0.88 value)')
    parser.add_argument('--eta', type=float, default=3.0, help='Scaling factor for SCE loss (intra-view)')
    parser.add_argument('--use_hard_neg', action='store_true', help='Use hard negative sampling (GC-HGNN does NOT use this, disabled by default)')
    parser.add_argument('--mask_rate', type=float, default=0.1, help='Masking rate for generative task (matching GC-HGNN)')
    parser.add_argument('--mask_mode', type=str, default='node', choices=['node', 'feature'], help='Masking mode: node-level or feature-level')
    # Location-aware sampling parameters (Reverted to 0.88 parameters)
    parser.add_argument('--use_location_aware', default=False, help='Use location-aware positive sampling (ENABLED by default)')
    parser.add_argument('--no_location_aware', dest='use_location_aware', action='store_false', help='Disable location-aware positive sampling')
    parser.add_argument('--pre_epoch', type=int, default=30, help='MetaPath2Vec pretraining epochs (from GC-HGNN)')
    parser.add_argument('--pre_embedding_dim', type=int, default=64, help='MetaPath2Vec embedding dimension')
    parser.add_argument('--pre_walk_length', type=int, default=10, help='MetaPath2Vec walk length')
    parser.add_argument('--pre_context_size', type=int, default=3, help='MetaPath2Vec context size (from GC-HGNN)')
    parser.add_argument('--pre_walks_per_node', type=int, default=3, help='MetaPath2Vec walks per node')
    parser.add_argument('--pre_num_negative_samples', type=int, default=3, help='MetaPath2Vec negative samples')
    parser.add_argument('--pre_batch_size', type=int, default=256, help='MetaPath2Vec batch size (from GC-HGNN)')
    parser.add_argument('--pre_lr', type=float, default=0.001, help='MetaPath2Vec learning rate (from GC-HGNN)')
    parser.add_argument('--La_pos_num', type=int, default=1, help='Number of location-aware positive samples per node (reverted to 0.88 value)')
    parser.add_argument('--Sa_pos_num', type=int, default=5, help='Number of semantic-aware positive samples per node')
    # parser.add_argument('--attn_drop', type=float, default=0.1)
    # parser.add_argument('--sample_rate', nargs='+', type=int, default=[6])
    # transformer related parameters (Reverted to 0.88 parameters)
    parser.add_argument('--t_hops', type=int, default=2,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=40,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=6,
                        help='Number of Transformer layers (reverted to 0.88 value: 4)')
    parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads (reverted to 0.88 value: 4)')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.1,
                        help='Dropout in the attention layer')
    # HANLayer encoder/decoder parameters
    parser.add_argument('--encoder', type=str, default='GCN', choices=['GCN', 'GAT', 'GIN'],
                        help='Encoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--decoder', type=str, default='GCN', choices=['GCN', 'GAT', 'GIN'],
                        help='Decoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--han_num_heads', type=int, default=1,
                        help='Number of attention heads for HANLayer')
    parser.add_argument('--enc_num_layer', type=int, default=1,
                        help='Number of encoder layers in Autoencoder')
    parser.add_argument('--dec_num_layer', type=int, default=1,
                        help='Number of decoder layers in Autoencoder')
    parser.add_argument('--remask_rate', type=float, default=0.5,
                        help='Remasking rate for Autoencoder decoder')

    # --------------------------------------------------------------------------------

    args, _ = parser.parse_known_args()

    return args


def dblp_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="dblp")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--exp_num', type=int, default=3, help='Number of experiments to run (reduced for faster testing, original: 10)')
    parser.add_argument('--hidden_dim', type=int, default=64, help='Hidden dimension (from best DBLP performance: mi_60=0.9347)')
    parser.add_argument('--nb_epochs', type=int, default=300, help='Training epochs (from best DBLP performance)')
    parser.add_argument('--gnn_branch_layer_num', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=512)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=30, help='Early stopping patience (from best DBLP performance)')
    parser.add_argument('--lr', type=float, default=0.0003, help='Learning rate (from best DBLP performance)')
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.9, help='Temperature parameter (from best DBLP performance)')
    parser.add_argument('--lam', type=float, default=0.1, help='Lambda for contrastive loss (from best DBLP performance)')
    parser.add_argument('--feat_drop', type=float, default=0.4, help='Feature dropout (from best DBLP performance)')
    # Loss function parameters (from best DBLP performance)
    parser.add_argument('--alpha', type=float, default=1.0, help='Weight for generative regularization loss (from best DBLP performance)')
    parser.add_argument('--beta', type=float, default=1.0, help='Weight for intra-view contrastive loss (from best DBLP performance)')
    parser.add_argument('--eta', type=float, default=3.0, help='Scaling factor for SCE loss (intra-view)')
    parser.add_argument('--use_hard_neg', action='store_true', help='Use hard negative sampling')
    parser.add_argument('--mask_rate', type=float, default=0.05, help='Masking rate for generative task (from best DBLP performance)')
    parser.add_argument('--mask_mode', type=str, default='node', choices=['node', 'feature'], help='Masking mode: node-level or feature-level')
    # Location-aware sampling parameters (from best DBLP performance)
    parser.add_argument('--use_location_aware', action='store_true', default=True, help='Use location-aware positive sampling (ENABLED by default, from best DBLP performance)')
    parser.add_argument('--no_location_aware', dest='use_location_aware', action='store_false', help='Disable location-aware positive sampling')
    parser.add_argument('--pre_epoch', type=int, default=30, help='MetaPath2Vec pretraining epochs (from best DBLP performance)')
    parser.add_argument('--pre_embedding_dim', type=int, default=64, help='MetaPath2Vec embedding dimension')
    parser.add_argument('--pre_walk_length', type=int, default=10, help='MetaPath2Vec walk length')
    parser.add_argument('--pre_context_size', type=int, default=3, help='MetaPath2Vec context size (from best DBLP performance)')
    parser.add_argument('--pre_walks_per_node', type=int, default=3, help='MetaPath2Vec walks per node')
    parser.add_argument('--pre_num_negative_samples', type=int, default=3, help='MetaPath2Vec negative samples')
    parser.add_argument('--pre_batch_size', type=int, default=256, help='MetaPath2Vec batch size (from best DBLP performance)')
    parser.add_argument('--pre_lr', type=float, default=0.001, help='MetaPath2Vec learning rate (from best DBLP performance)')
    parser.add_argument('--La_pos_num', type=int, default=1, help='Number of location-aware positive samples per node (from best DBLP performance)')
    parser.add_argument('--Sa_pos_num', type=int, default=5, help='Number of semantic-aware positive samples per node')

    # transformer related parameters
    parser.add_argument('--t_hops', type=int, default=1,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=45,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=5,
                        help='Number of Transformer layers')
    parser.add_argument('--t_n_heads', type=int, default=3,
                        # parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.1,
                        help='Dropout in the attention layer')
    # HANLayer encoder/decoder parameters
    parser.add_argument('--encoder', type=str, default='GAT', choices=['GCN', 'GAT', 'GIN'],
                        help='Encoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--decoder', type=str, default='GAT', choices=['GCN', 'GAT', 'GIN'],
                        help='Decoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--han_num_heads', type=int, default=1,
                        help='Number of attention heads for HANLayer')
    parser.add_argument('--enc_num_layer', type=int, default=1,
                        help='Number of encoder layers in Autoencoder')
    parser.add_argument('--dec_num_layer', type=int, default=1,
                        help='Number of decoder layers in Autoencoder')
    parser.add_argument('--remask_rate', type=float, default=0.5,
                        help='Remasking rate for Autoencoder decoder')

    # --------------------------------------------------------------------------------

    args, _ = parser.parse_known_args()

    return args

def freebase_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="freebase")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3838)
    parser.add_argument('--exp_num', type=int, default=3, help='Number of experiments to run (reduced for faster testing, original: 10)')
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--nb_epochs', type=int, default=1000, help='Number of training epochs (reduced for faster testing)')
    parser.add_argument('--gnn_branch_layer_num', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=256)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=30, help='Early stopping patience (reduced for faster testing)')
    parser.add_argument('--lr', type=float, default=0.0016)
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--lam', type=float, default=0.7)
    parser.add_argument('--feat_drop', type=float, default=0.6)
    # Loss function parameters (from loss redesign document)
    parser.add_argument('--alpha', type=float, default=1.0, help='Weight for generative regularization loss')
    parser.add_argument('--beta', type=float, default=1.0, help='Weight for intra-view contrastive loss')
    parser.add_argument('--eta', type=float, default=3.0, help='Scaling factor for SCE loss (intra-view)')
    parser.add_argument('--use_hard_neg', action='store_true', help='Use hard negative sampling')
    parser.add_argument('--mask_rate', type=float, default=0.1, help='Masking rate for generative task (0.15-0.3 recommended)')
    parser.add_argument('--mask_mode', type=str, default='node', choices=['node', 'feature'], help='Masking mode: node-level or feature-level')
    # Location-aware sampling parameters (from GC-HGNN)
    parser.add_argument('--use_location_aware', action='store_true', help='Use location-aware positive sampling')
    parser.add_argument('--pre_epoch', type=int, default=30, help='MetaPath2Vec pretraining epochs')
    parser.add_argument('--pre_embedding_dim', type=int, default=64, help='MetaPath2Vec embedding dimension')
    parser.add_argument('--pre_walk_length', type=int, default=10, help='MetaPath2Vec walk length')
    parser.add_argument('--pre_context_size', type=int, default=3, help='MetaPath2Vec context size')
    parser.add_argument('--pre_walks_per_node', type=int, default=3, help='MetaPath2Vec walks per node')
    parser.add_argument('--pre_num_negative_samples', type=int, default=3, help='MetaPath2Vec negative samples')
    parser.add_argument('--pre_batch_size', type=int, default=256, help='MetaPath2Vec batch size')
    parser.add_argument('--pre_lr', type=float, default=0.001, help='MetaPath2Vec learning rate')
    parser.add_argument('--La_pos_num', type=int, default=5, help='Number of location-aware positive samples per node')
    parser.add_argument('--Sa_pos_num', type=int, default=10, help='Number of semantic-aware positive samples per node')

    # transformer related parameters
    parser.add_argument('--t_hops', type=int, default=8,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=20,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=1,
                        help='Number of Transformer layers')
    parser.add_argument('--t_n_heads', type=int, default=2,
                        # parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.7,
                        help='Dropout in the attention layer')
    # HANLayer encoder/decoder parameters
    parser.add_argument('--encoder', type=str, default='GAT', choices=['GCN', 'GAT', 'GIN'],
                        help='Encoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--decoder', type=str, default='GAT', choices=['GCN', 'GAT', 'GIN'],
                        help='Decoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--han_num_heads', type=int, default=1,
                        help='Number of attention heads for HANLayer')
    parser.add_argument('--enc_num_layer', type=int, default=1,
                        help='Number of encoder layers in Autoencoder')
    parser.add_argument('--dec_num_layer', type=int, default=1,
                        help='Number of decoder layers in Autoencoder')
    parser.add_argument('--remask_rate', type=float, default=0.1,
                        help='Remasking rate for Autoencoder decoder')

    # --------------------------------------------------------------------------------

    args, _ = parser.parse_known_args()
    return args

def academic_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="academic")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--exp_num', type=int, default=3, help='Number of experiments to run (reduced for faster testing, original: 10)')
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--nb_epochs', type=int, default=200, help='Number of training epochs (reduced for faster testing)')
    parser.add_argument('--gnn_branch_layer_num', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=256)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience (reduced for faster testing)')
    parser.add_argument('--lr', type=float, default=0.009)
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.2)
    parser.add_argument('--lam', type=float, default=0.1)
    parser.add_argument('--feat_drop', type=float, default=0.7)
    # Loss function parameters (from loss redesign document)
    parser.add_argument('--alpha', type=float, default=1.0, help='Weight for generative regularization loss')
    parser.add_argument('--beta', type=float, default=1.0, help='Weight for intra-view contrastive loss')
    parser.add_argument('--eta', type=float, default=3.0, help='Scaling factor for SCE loss (intra-view)')
    parser.add_argument('--use_hard_neg', action='store_true', help='Use hard negative sampling')
    parser.add_argument('--mask_rate', type=float, default=0.05, help='Masking rate for generative task (0.15-0.3 recommended)')
    parser.add_argument('--mask_mode', type=str, default='node', choices=['node', 'feature'], help='Masking mode: node-level or feature-level')
    # Location-aware sampling parameters (from GC-HGNN)
    parser.add_argument('--use_location_aware', action='store_true', help='Use location-aware positive sampling')
    parser.add_argument('--pre_epoch', type=int, default=30, help='MetaPath2Vec pretraining epochs')
    parser.add_argument('--pre_embedding_dim', type=int, default=64, help='MetaPath2Vec embedding dimension')
    parser.add_argument('--pre_walk_length', type=int, default=10, help='MetaPath2Vec walk length')
    parser.add_argument('--pre_context_size', type=int, default=3, help='MetaPath2Vec context size')
    parser.add_argument('--pre_walks_per_node', type=int, default=3, help='MetaPath2Vec walks per node')
    parser.add_argument('--pre_num_negative_samples', type=int, default=3, help='MetaPath2Vec negative samples')
    parser.add_argument('--pre_batch_size', type=int, default=256, help='MetaPath2Vec batch size')
    parser.add_argument('--pre_lr', type=float, default=0.001, help='MetaPath2Vec learning rate')
    parser.add_argument('--La_pos_num', type=int, default=1, help='Number of location-aware positive samples per node')
    parser.add_argument('--Sa_pos_num', type=int, default=5, help='Number of semantic-aware positive samples per node')

    # transformer related parameters
    parser.add_argument('--t_hops', type=int, default=4,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=20,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=2,
                        help='Number of Transformer layers')
    parser.add_argument('--t_n_heads', type=int, default=4,
                        # parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.1,
                        help='Dropout in the attention layer')
    # HANLayer encoder/decoder parameters
    parser.add_argument('--encoder', type=str, default='GAT', choices=['GCN', 'GAT', 'GIN'],
                        help='Encoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--decoder', type=str, default='GAT', choices=['GCN', 'GAT', 'GIN'],
                        help='Decoder type for HANLayer (GCN, GAT, or GIN), default: GAT')
    parser.add_argument('--han_num_heads', type=int, default=1,
                        help='Number of attention heads for HANLayer')
    parser.add_argument('--enc_num_layer', type=int, default=1,
                        help='Number of encoder layers in Autoencoder')
    parser.add_argument('--dec_num_layer', type=int, default=1,
                        help='Number of decoder layers in Autoencoder')
    parser.add_argument('--remask_rate', type=float, default=0.5,
                        help='Remasking rate for Autoencoder decoder')

    # --------------------------------------------------------------------------------

    args, _ = parser.parse_known_args()
    return args
def set_params():
    if dataset == "acm":
        args = acm_params()
    elif dataset == "dblp":
        args = dblp_params()
    elif dataset == "freebase":
        args = freebase_params()
    elif dataset == "academic":
        args = academic_params()

    return args
