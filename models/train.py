from models.layers import *
from tqdm import tqdm
from models.noise_engineering import apply_masking, data_aug, masked_fraction


def resolve_training_config(config):
    """Resolve masking/dropout settings from a model_param config mapping.

    Missing keys keep the legacy baseline behavior: one noise_rate controls
    both dropout and masking, using the original batch-level mask. The branch
    contains no adaptive loss, so the only supported loss_type is 'modal'.
    """
    fallback = float(config.get('noise_rate', 0.0))
    mask_mode = config.get('mask_mode', 'batch_legacy')
    if mask_mode not in ('batch_legacy', 'per_instance'):
        raise ValueError('invalid mask_mode: %r' % (mask_mode,))
    loss_type = config.get('loss_type', 'modal')
    if loss_type != 'modal':
        raise ValueError("Experiment B only supports loss_type='modal'")
    mask_rate = float(config.get('mask_rate', fallback))
    dropout = float(config.get('dropout', fallback))
    if not 0.0 <= mask_rate <= 1.0:
        raise ValueError('mask_rate must be in [0, 1]')
    if not 0.0 <= dropout <= 1.0:
        raise ValueError('dropout must be in [0, 1]')
    return {
        'mask_mode': mask_mode,
        'mask_rate': mask_rate,
        'dropout': dropout,
        'loss_type': loss_type,
    }


# Model Training
def train(samples, config):
    # hyperparameters
    batch_size = config['batch_size']
    epochs = config['epochs']
    in_dim = config['in_dim']
    hidden_dim = config['hidden_dim']
    out_dim = config['out_dim']
    resolved = resolve_training_config(config)
    dropout = resolved['dropout']
    mask_rate = resolved['mask_rate']
    mask_mode = resolved['mask_mode']
    num_layers = config['num_layers']
    norm = config['norm']
    aug_multiple = config['aug_multiple']
    
    PATIENCE = 5
    early_stop_threshold = 1e-3
    prev_loss = np.inf
    stop_count = 0
    
    # model init
    model = GraphSAGE(in_dim, hidden_dim, out_dim, dropout, mask_rate, num_layers, norm)
    best_state_dict= model.state_dict()

    # Loss = nn.MSELoss()
    modal_loss = ModalLoss(config['feat_span'])
    opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=5)
    dataloader = create_dataloader(samples, batch_size, shuffle=False)
    for epoch in tqdm(range(epochs)):
        running_loss = []
        running_masked_fraction = []
        for batch_samples in dataloader:
            for _ in range(aug_multiple):
                _, graphs, inputs = batch_samples
                opt.zero_grad()
                aug_gs, aug_inputs = apply_masking(
                    graphs, inputs, mask_rate, mask_mode
                )
                running_masked_fraction.append(
                    masked_fraction(inputs, aug_inputs)
                )
                outputs = model(aug_gs, aug_inputs)
                # loss = Loss(outputs, aug_inputs)
                loss = modal_loss(outputs, aug_inputs)
                loss.backward()
                opt.step()
                running_loss.append(loss.item())
        epoch_loss = np.mean(running_loss)
        epoch_masked_fraction = float(np.mean(running_masked_fraction))
        if prev_loss - epoch_loss < early_stop_threshold:
            stop_count += 1
            if stop_count == PATIENCE:
                print('Early stopping')
                model.load_state_dict(best_state_dict)
                break
        else:
            best_state_dict = model.state_dict()
            stop_count = 0
            prev_loss = epoch_loss
        print(
            f'epoch {epoch} loss: {epoch_loss:.6f} '
            f'mask_mode: {mask_mode} mask_rate: {mask_rate} '
            f'dropout: {dropout} '
            f'masked_fraction: {epoch_masked_fraction:.6f}'
        )
        scheduler.step(np.mean(running_loss))
    return model
