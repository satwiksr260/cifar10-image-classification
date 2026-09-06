import torch
import torch.nn as nn
import torch.optim as optim

def train(model, epochs, train_loader, device):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad,model.parameters()),lr=0.001)
    history = {"loss":[],"accuracy": []}
    for epoch in range(epochs):
        model.train()
        total_loss=0
        correct=0
        total=0
        for images,labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs,labels)

            loss.backward()

            optimizer.step()
            total_loss+=loss.item()
            predicted = outputs.argmax(dim=1)
            correct+=(predicted==labels).sum().item()
            total+=labels.size(0)

        average_loss = total_loss/len(train_loader)
        accuracy = (correct/total)*100
        history["loss"].append(average_loss)

        history["accuracy"].append(accuracy)
        print(f"Epoch [{epoch+1}/{epochs}] "
            f"Accuracy: {accuracy:.2f} "
            f"Loss: {average_loss:.4f}")

    return history

            