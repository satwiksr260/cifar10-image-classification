import torchvision
from torchvision import transforms

CLASSES = ("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")

def load_cifar10():
    train_transform = transforms.Compose([transforms.Resize((224,224)),
                                          transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(),
                                          transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])])
    test_transform = transforms.Compose([transforms.Resize((224,224)),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])])
    train_dataset = torchvision.datasets.CIFAR10(root='./data',train=True,download=True,transform=train_transform)
    test_dataset = torchvision.datasets.CIFAR10(root='./data',train=False,download=True,transform=test_transform)
    return train_dataset,test_dataset



