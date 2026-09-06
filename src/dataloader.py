from torch.utils.data import DataLoader

def create_dataloaders(train_dataset,test_dataset):
    train_loader = DataLoader(train_dataset,batch_size=128,shuffle=True)
    test_loader = DataLoader(test_dataset,batch_size=128,shuffle=False)
    return train_loader,test_loader


