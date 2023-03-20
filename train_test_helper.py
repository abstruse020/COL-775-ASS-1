import torch

def train_one_epoch(model, data_loader, criterion, optimizer, device, scheduler = None):
    
    total_correct = 0
    running_loss = 0.0
    total_batch = 0
    prediction_list = []
    label_list = []
    
    model.train()
    for batch, (image, label) in enumerate(data_loader):
        
        image, label = image.to(device), label.to(device)
        optimizer.zero_grad()
        
        output = model(image)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        pred_val, pred_ind = torch.max(output.data, 1)
        prediction_list += list(pred_ind.cpu())
        label_list += list(label.cpu())
        
        batch_correct = (pred_ind == label).float().sum().item()
        batch_total = len(label)
        # print(f'label:{label}')
        total_correct += batch_correct
        
        # if batch %100==0:
        #     loss = loss.item() 
        #     print(f'\t\tbatch:{batch+1:<4}, loss:{loss:<7f}')
    
    if scheduler is not None:
        scheduler.step()
        
    epoch_loss = running_loss/len(data_loader)
    epoch_acc = total_correct/len(data_loader.dataset)
    # print(f'\tloss:{epoch_loss:<7f}, train accuracy:{epoch_acc:<5f}')
    label_list = torch.tensor(label_list)
    prediction_list = torch.tensor(prediction_list)
    
    return epoch_loss, epoch_acc, prediction_list, label_list

def test(model, data_loader, criterion, device):
    total = len(data_loader.dataset)
    batches = len(data_loader)
    test_loss, correct = 0, 0
    prediction_list = []
    label_list = []
    
    model.eval()
    with torch.no_grad():
        for batch, (image, label) in enumerate(data_loader):

            image, label = image.to(device), label.to(device)
            output = model(image)
            test_loss += criterion(output, label).item()
            
            _, prediction = torch.max(output.data, 1)
            prediction_list += list(prediction.cpu())
            label_list += list(label.cpu())
            
            correct += (output.argmax(1) == label).type(torch.float).sum().item()
    test_loss = test_loss/batches
    test_acc  = correct/total
    # print(f"\tval loss:{test_loss:<7f},  val accuracy:{test_acc:<5f}")
    label_list = torch.tensor(label_list)
    prediction_list = torch.tensor(prediction_list)
    
    return test_loss, test_acc, prediction_list, label_list
