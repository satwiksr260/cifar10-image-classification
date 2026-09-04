import matplotlib.pyplot as plt
import torch
from src.dataset import load_cifar10,CLASSES
from models.cnn import CNN
from src.dataloader import create_dataloaders
train_dataset,test_dataset = load_cifar10()

train_loader,test_loader = create_dataloaders(train_dataset,test_dataset)


images,labels = next(iter(train_loader))

print("Images : ", images.shape)
print("Labels : ", labels.shape)


"""fig,axes = plt.subplots(2,5,figsize=(10,5))

model = CNN()
x = torch.randn(4,3,32,32)
output = model(x)
print(output.shape)"""



'''for i in range(10):
    image,label = train_dataset[i]
    image = image.permute(1,2,0)
    row = i//5
    column = i%5
    axes[row,column].imshow(image)
    axes[row,column].set_title(CLASSES[label])
    axes[row,column].axis("off")

plt.show()'''