from models.layers import *
from tqdm import tqdm
from models.noise_engineering import data_aug

# Model Training
def _is_loss_improvement(prev_loss, loss, threshold):
    """Preserve the baseline early-stopping comparison exactly.

    The baseline treats a loss as improved when ``prev_loss - loss`` is not
    smaller than the threshold. AdaptiveModalLoss may itself be negative, so
    callers must pass the unweighted reconstruction loss here.
    """
    return not (prev_loss - loss < threshold)


def train(samples, config):
    # hyperparameters
    batch_size = config['batch_size']
    epochs = config['epochs']
    in_dim = config['in_dim']
    hidden_dim = config['hidden_dim']
    out_dim = config['out_dim']
    dropout = mask_rate = config['noise_rate']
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
    criterion = AdaptiveModalLoss(config['feat_span']).to(
        next(model.parameters()).device
    )
    opt = torch.optim.Adam(
        list(model.parameters()) + list(criterion.parameters()),
        lr=config['learning_rate']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=5)
    dataloader = create_dataloader(samples, batch_size, shuffle=False)
    for epoch in tqdm(range(epochs)):
        running_loss = []
        running_raw_loss = []
        for batch_samples in dataloader:
            for _ in range(aug_multiple):
                _, graphs, inputs = batch_samples
                opt.zero_grad()
                aug_gs, aug_inputs = data_aug(graphs, inputs, model.mask_rate)
                outputs = model(aug_gs, aug_inputs)
                # loss = Loss(outputs, aug_inputs)
                loss = criterion(outputs, aug_inputs)
                with torch.no_grad():
                    raw_loss = modal_loss(outputs, aug_inputs)
                loss.backward()
                opt.step()
                running_loss.append(loss.item())
                running_raw_loss.append(raw_loss.item())
        epoch_loss = np.mean(running_loss)
        epoch_raw_loss = np.mean(running_raw_loss)
        weights = criterion.get_weights()
        print(
            f'epoch {epoch} adaptive_loss: {epoch_loss:.6f} '
            f'raw_modal_loss: {epoch_raw_loss:.6f} weights: {weights}'
        )
        if _is_loss_improvement(prev_loss, epoch_raw_loss, early_stop_threshold):
            best_state_dict = model.state_dict()
            stop_count = 0
            prev_loss = epoch_raw_loss
        else:
            stop_count += 1
            if stop_count == PATIENCE:
                print('Early stopping')
                model.load_state_dict(best_state_dict)
                break
        scheduler.step(epoch_raw_loss)
    model.modal_loss_weights = criterion.get_weights()
    return model
