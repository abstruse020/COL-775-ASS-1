import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from tqdm.notebook import tqdm
import os

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from torchmetrics.classification import MulticlassF1Score
from models.resnet_1_1 import Resnet
from train_test_helper import train_one_epoch, test
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, MultiplicativeLR, MultiStepLR


def main():
    experiment_set = 'Q1_1_2_b'
    description = "Q1.1b, Vanila SGD optim, StepLr scheduler 0.5 after 3 steps"
    tb_tag = "StepLr"

    lr = 0.1
    epochs = 100
    l2_decay = 0
    momentum = 0.0

    n = 2
    r = 10
    batch_size = 128

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    summary_writer_path = f'runs/{experiment_set}_{timestamp}'
    writer = SummaryWriter(summary_writer_path)

    save_model_folder = "./results/" + experiment_set + "/"
    os.makedirs(os.path.dirname(save_model_folder), exist_ok=True)
    info_file = save_model_folder + "info.txt"
    with open(info_file, '+w') as f:
        content_list = f"exp set:{experiment_set},description:{description},lr:{lr},summary_writer_path:{summary_writer_path}"
        f.write(content_list)

    result_file = save_model_folder + "result.csv"
    result_columns= ['epochs', 'train_loss', 'train_acc', 'train_f1_macro', 'train_f1_micro',
                     'test_loss', 'test_acc', 'test_f1_macro', 'test_f1_micro']

    with open(result_file, '+w') as f:
        content_list = ','.join(result_columns) + '\n'
        f.write(content_list)



    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


    dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform)

    ## For part 1.1b
    trainloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                              shuffle=True, num_workers=2)

    # trainset, valset = torch.utils.data.random_split(dataset, (40_000, 10_000))

    # trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
    #                                           shuffle=True, num_workers=2)

    # valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size,
    #                                           shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                           download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                             shuffle=False, num_workers=2)

    classes = ('plane', 'car', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device',device)

    model = Resnet(n=n, r=r).to(device)

    ## Setting optimizer and loss
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr = lr, momentum = momentum, weight_decay=l2_decay)
    scheduler = StepLR(optimizer, step_size=3, gamma=0.5)    

    ## Training the model

    f1_macro_metric = MulticlassF1Score(num_classes=10, average='macro')
    f1_micro_metric = MulticlassF1Score(num_classes=10, average='micro')

    best_testloss = 1_000_000

    for epoch in tqdm(range(epochs), total=epochs):

        train_loss, train_acc, train_prediction, train_label = train_one_epoch(model= model, data_loader=trainloader,
                                                                  criterion=criterion, optimizer=optimizer, device=device)
        scheduler.step()
        test_loss, test_acc, test_prediction, test_label = test(model=model, data_loader=testloader, criterion=criterion, device=device)

        f1_macro_train = f1_macro_metric(train_prediction, train_label).item()
        f1_micro_train = f1_micro_metric(train_prediction, train_label).item()
        f1_macro_test = f1_macro_metric(test_prediction, test_label).item()
        f1_micro_test = f1_micro_metric(test_prediction, test_label).item()


        writer.add_scalars(f'Loss/Train vs Test {tb_tag}', {'Train': train_loss, 'Test': test_loss}, epoch + 1)
        writer.add_scalars(f'Accuracy/Train vs Test {tb_tag}', {'Train': train_acc, 'Test': test_acc}, epoch + 1)
        writer.add_scalars(f'F1 Macro/Train vs Test {tb_tag}', {'Train': f1_macro_train, 'Test': f1_macro_test}, epoch + 1)
        writer.add_scalars(f'F1 Micro/Train vs Test {tb_tag}', {'Train': f1_micro_train, 'Test': f1_micro_test}, epoch + 1)
        writer.flush()
        content_list = [epoch, train_loss, train_acc, f1_macro_train, f1_micro_train, test_loss, test_acc, f1_macro_test, f1_micro_test]
        with open(result_file, 'a') as f:
            content_list = ','.join([str(s) for s in content_list]) + '\n'
            f.write(content_list)

        print(f"Epoch:{epoch}| train loss:{train_loss:<7f}| train acc:{train_acc:<5f}| test loss:{test_loss:<7f}| test acc:{test_acc:<5f}")

        if test_loss < best_testloss:
            best_testloss = test_loss
            best_model_path = f"{save_model_folder}best_model.pth"
            torch.save(model.state_dict(), best_model_path)

        if epoch % 10 == 9:
            model_path = f"{save_model_folder}model_{timestamp}_{epoch}.pth"
            torch.save(model.state_dict(), model_path)
        
if __name__=="__main__":
    main()