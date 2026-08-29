import matplotlib.pyplot as plt
from src.dataset import load_cifar10,CLASSES

train_dataset,test_dataset = load_cifar10()

fig,axes = plt.subplots(2,5,figsize=(10,5))

for i in range(10):
    image,label = train_dataset[i]
    image = image.permute(1,2,0)
    row = i//5
    column = i%5
    axes[row,column].imshow(image)
    axes[row,column].set_title(CLASSES[label])
    axes[row,column].axis("off")

plt.show()