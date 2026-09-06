import torch

def evaluate(model,test_loader,device):
    model = model.to(device)
    model.eval()
    correct=0
    total=0
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for images,labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            correct += (predicted==labels).sum().item()
            total+=labels.size(0)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    accuracy = (correct/total)*100
    print(f"Accuracy : {accuracy:.2f}")
    return accuracy , all_predictions , all_labels