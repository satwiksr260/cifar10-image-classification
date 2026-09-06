import matplotlib.pyplot as plt
import torch
from src.dataset import load_cifar10,CLASSES
from models.cnn import CNN
from src.dataloader import create_dataloaders
from src.train import train
from src.evaluation import evaluate
from models.ResNet import ResNet18
from src.results import generate_results

def main():
    train_dataset,test_dataset = load_cifar10()

    train_loader,test_loader = create_dataloaders(train_dataset,test_dataset)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    '''images,labels = next(iter(train_loader))'''

    '''print("Images : ", images.shape)
    print("Labels : ", labels.shape)'''


    """fig,axes = plt.subplots(2,5,figsize=(10,5))"""

    model = ResNet18()

    model.load_state_dict(torch.load("models/resnet18_cifar10.pth",map_location=device))

    accuracy,labels,predictions = evaluate(model,test_loader,device)
    generate_results(labels,predictions)


if __name__ == "__main__" : 
    main()

'''for i in range(10):
    image,label = train_dataset[i]
    image = image.permute(1,2,0)
    row = i//5
    column = i%5
    axes[row,column].imshow(image)
    axes[row,column].set_title(CLASSES[label])
    axes[row,column].axis("off")

plt.show()'''