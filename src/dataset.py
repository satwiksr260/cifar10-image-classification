import torchvision
from torchvision import transforms

CLASSES = ("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")

def load_cifar10():
    transform = transforms.ToTensor()
    train_dataset = torchvision.datasets.CIFAR10(root='./data',train=True,download=True,transform=transform)
    test_dataset = torchvision.datasets.CIFAR10(root='./data',train=False,download=True,transform=transform)
    return train_dataset,test_dataset



