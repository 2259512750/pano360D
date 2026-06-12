from __future__ import absolute_import, division, print_function
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import argparse
import csv
import sys
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(base_dir)
import cv2
import numpy as np
import time
import tqdm
import torch
import math
torch.cuda.empty_cache()
import torch.optim as optim

from torch.utils.data import DataLoader
from PanoFormer import losses
from PanoFormer.network.dense_to_sparse import UniformSampling, SimulatedStereo
torch.manual_seed(100)
torch.cuda.manual_seed(100)
from PanoFormer.metrics2 import AverageMeter, Result
import PanoFormer.loss_gradient as loss_g
from PanoFormer.network.binetwork.transmodel21 import Panoformer as transmodel2


import PanoFormer.utils as utils
from PanoFormer.dataloads.holi_dataloader import HOLIDataset

model_names = ['transmodel2']
input_names = ['rgb', 'rgbw']
loss_names = ['l1', 'l2', 'bin', 'berhu']
opt_names = ['sgd', 'adam']
data_names = ['holicity']

parser = argparse.ArgumentParser(description="360 Degree Panorama Depth Estimation Training")

# system settings
parser.add_argument("--num_workers", type=int, default=16, help="number of dataloader workers")


# model settings
# parser.add_argument("--model_name", type=str, default="panodepth", help="folder to save the model in")

# optimization settings
parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate")


# loading and logging settings/home/qy/PycharmProject/panorformer/PanoFormer/tmp/panodepth/models/weights_pretrain
parser.add_argument("--load_weights_dir", default='/home/qy/PycharmProject/panorformer/PanoFormer/tmp/panodepth/models/weights_pretrain')
# parser.add_argument("--load_weights_dir", default='/home/qy/project/PanoFormer/tmp/panodepth/models/weights_pretrain', type=str, help="folder of model to load")#, default='./tmp_abl_offset/panodepth/models/weights_49'
# parser.add_argument("--load_weights_dir", default='/home/qy/project/panoformer/PanoFormer/tmp/panodepth/models/weights_pretrain', type=str, help="folder of model to load" )
parser.add_argument("--log_dir", type=str, default=os.path.join(os.path.dirname(__file__), "tmp"), help="log directory")
parser.add_argument("--log_frequency", type=int, default=100, help="number of batches between each tensorboard log")#一个epoch中每100个batch保存一次
parser.add_argument("--save_frequency", type=int, default=2, help="number of epochs between each save")#TODO: 修改模型保存的频率1为50

# data augmentation settings
parser.add_argument("--disable_color_augmentation", action="store_true", help="if set, do not use color augmentation")
parser.add_argument("--disable_LR_filp_augmentation", action="store_true",
                    help="if set, do not use left-right flipping augmentation")
parser.add_argument("--disable_yaw_rotation_augmentation", action="store_true",
                    help="if set, do not use yaw rotation augmentation")


modality_names = ['rgb', 'rgbd', 'd']
parser.add_argument('--modality', '-m', metavar='MODALITY', default='rgb', choices=modality_names,
                        help='modality: ' + ' | '.join(modality_names) + ' (default: rgb)')
parser.add_argument("--gpu_devices", type=int, nargs="+", default=[0], help="available gpus")
parser.add_argument('--print-freq', '-p', default=500, type=int,
                        metavar='N', help='print frequency (default: 10)')
parser.add_argument('-loss', '--criterion', metavar='LOSS', default='berhu', choices=loss_names,
                        help='loss function: ' + ' | '.join(loss_names) + ' (default: l1)')

parser.add_argument('--max-depth', default=80, type=float, metavar='D',
                        help='cut-off depth of sparsifier, negative values means infinity (default: inf [m])')
sparsifier_names = [x.name for x in [UniformSampling, SimulatedStereo]]
parser.add_argument('--sparsifier', metavar='SPARSIFIER', default=UniformSampling.name, choices=sparsifier_names,
                        help='sparsifier: ' + ' | '.join(sparsifier_names) + ' (default: ' + UniformSampling.name + ')')
parser.add_argument('-s', '--num-samples', default=2000, type=int, metavar='N',
                        help='number of sparse depth samples (default: 0)')

parser.add_argument('--arch', '-a', metavar='ARCH', default='transmodel2', choices=model_names,
                        help='model architect   ure: ' + ' | '.join(model_names) + ' (default: resnet18)')
parser.add_argument("--batch_size", type=int, default=4, help="batch size")
parser.add_argument("--epochs", type=int, default=100, help="number of epochs")#TODO: 修改epoch
parser.add_argument('--data', metavar='DATA', default='holicity',
                        choices = data_names,
                        help = 'dataset: ' + ' | '.join(data_names) + ' (default: nyudepthv2)')
parser.add_argument('--input', '-i', metavar='input', default='rgbw', choices=input_names,
                        help='input name: ' + ' | '.join(input_names) + ' (default: rgb)')


parser.add_argument('-e', '--evaluate', dest='evaluate', type=str,
                    default='',
                        help='evaluate model on validation set')



args = parser.parse_args()
fieldnames = ['mae', 'mre', 'rmse', 'delta1', 'delta2', 'delta3']
best_result = Result()
best_result.set_to_worst()

def gradient(x):
    gradient_model = loss_g.Gradient_Net()
    g_x, g_y = gradient_model(x)
    return g_x, g_y
def create_data_loaders(args):
    # Data loading code
    print("=> creating data loaders ...")
    if args.data != 'holicity':
        raise ValueError("Only Holicity is kept in this cleaned project.")

    rgb_path = '/workspace/datasets/holicity/pan512'
    gt_path = '/workspace/datasets/holicity/panorama-depth'

    train_rgb_dir = os.path.join(rgb_path, 'train')
    train_depth_dir = os.path.join(gt_path, 'train')

    val_rgb_dir = os.path.join(rgb_path, 'val')
    val_depth_dir = os.path.join(gt_path, 'val')
    sparsifier = None
    max_depth = args.max_depth if args.max_depth >= 0.0 else np.inf
    if args.sparsifier == UniformSampling.name:
        sparsifier = UniformSampling(num_samples=args.num_samples, max_depth=max_depth)
    elif args.sparsifier == SimulatedStereo.name:
        sparsifier = SimulatedStereo(num_samples=args.num_samples, max_depth=max_depth)
    train_dataset = HOLIDataset(train_rgb_dir, train_depth_dir, type='train', modality='rgbd', sparsifier=sparsifier)
    val_dataset = HOLIDataset(val_rgb_dir, val_depth_dir, type='val', modality='rgbd', sparsifier=sparsifier)

    return train_dataset, val_dataset

def create_weight():
    path = '/workspace/datasets/holicity/pan512/train/2008-07/8heFyix0weuW7Kzd6A_BLg.jpg'
    # path = '/workspace/datasets/holicity/pan512/train/2008-07/8heFyix0weuW7Kzd6A_BLg.jpg'
    equi_inputs = cv2.imread(path)

    # TODO:生成权重图
    h, w, _ = equi_inputs.shape
    late = np.pi / 2
    tensor = torch.zeros(h, w)
    tensor = tensor.cuda()
    tensor1 = torch.zeros(h, w)
    tensor1 = tensor1.cuda()
    for row in range(h):
        for j in range(w):
            per = np.pi / h
            lat = late - (np.pi / h) * row
            weight = np.cos(lat)
            tensor[row, j] = weight
            tensor1[row, j] = 1 - weight
    tensor = tensor.cuda()
    tensor1 = tensor1.cuda()
    tensor = torch.unsqueeze(tensor, 0)
    tensor = torch.unsqueeze(tensor, 0)

    return tensor


def main():
    global args, best_result, output_directory, train_csv, test_csv

    start_epoch = 0
    tensor = create_weight()  # 生成tensor
    # tensor =None

    criterion = []
    if args.criterion == 'berhu':
        criterion = losses.BerhuLoss().cuda()
    if args.criterion == 'bin':
        criterion2 = losses.Binloss().cuda()
        criterion = [criterion2]
    if args.criterion == 'bt':
        criterion1 = losses.BerhuLoss().cuda()
        criterion2 = losses.Binloss().cuda()
        criterion = [criterion1, criterion2]

    if args.evaluate:
        # for i in range(37):
        #     path = '/home/qy/PycharmProject/panorformer/PanoFormer/network/cnn/results/holicity.arch=cnn_rgb.bs=2.input=rgb1'
        #     args.evaluate = os.path.join(path, 'checkpoint-' + str(2*i) + '.pth.tar')
        #     print(args.evaluate)
        #     assert os.path.isfile(args.evaluate), \
        #     "=> no best model found at '{}'".format(args.evaluate)
        #     print("=> loading best model '{}'".format(args.evaluate))
        #     checkpoint = torch.load(args.evaluate)
        #     output_directory = os.path.dirname(args.evaluate)
        #     args = checkpoint['args']
        #     start_epoch = checkpoint['epoch'] + 1
        #     best_result = checkpoint['best_result']
        #     model = checkpoint['model']
        #     print("=> loaded best model (epoch {})".format(checkpoint['epoch']))
        #     _, val_dataset = create_data_loaders(args)
        #     val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=8, num_workers=12,
        #                                              prefetch_factor=2, shuffle=False, pin_memory=True,
        #                                              drop_last=True)
        #     args.evaluate = True
        #     test_csv = os.path.join(output_directory, 'test.csv')
        #     # validate(val_loader, model, criterion, checkpoint['epoch'], tensor)
        #     test(val_loader, model, checkpoint['epoch'], test_csv, args.arch, tensor)

        # path = '/home/qy/PycharmProject/panorformer/PanoFormer/network/cnn/results/holicity.arch=cnn_rgb.bs=2.input=rgb1'
        # args.evaluate = os.path.join(path, 'checkpoint-' + str(2*i) + '.pth.tar')
        print(args.evaluate)
        assert os.path.isfile(args.evaluate), \
            "=> no best model found at '{}'".format(args.evaluate)
        print("=> loading best model '{}'".format(args.evaluate))
        checkpoint = torch.load(args.evaluate)
        output_directory = os.path.dirname(args.evaluate)
        args = checkpoint['args']
        start_epoch = checkpoint['epoch'] + 1
        best_result = checkpoint['best_result']
        model = checkpoint['model']
        print("=> loaded best model (epoch {})".format(checkpoint['epoch']))
        _, val_dataset = create_data_loaders(args)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=8, num_workers=12,
                                                 prefetch_factor=2, shuffle=False, pin_memory=True,
                                                 drop_last=True)
        args.evaluate = True
        test_csv = os.path.join(output_directory, 'test.csv')
        # validate(val_loader, model, criterion, checkpoint['epoch'], tensor)
        test(val_loader, model, checkpoint['epoch'], test_csv, args.arch, tensor)

        return
    else:
        train_dataset, val_dataset = create_data_loaders(args)
        # set batch size to be 1 for validation
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=16, prefetch_factor=2, drop_last=True, pin_memory=True, sampler=None
        )

        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, num_workers=16, prefetch_factor=2, shuffle=False, pin_memory=True,
                                                      drop_last=True)

        #GPU的环境
        device = torch.device("cuda" if len(args.gpu_devices) else "cpu")
        gpu_devices = ','.join([str(id) for id in args.gpu_devices])
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_devices
        # log_path = os.path.join(args.log_dir, args.model_name)  # log_dir ='home/.../PanoFomer/tmp'

        print("=> data loaders created.")
        if args.arch != 'transmodel2':
            raise ValueError("Only transmodel2 is kept in this cleaned project.")
        model = transmodel2()


        model.to(device)# TODO:单卡
        # model = torch.nn.DataParallel(model).cuda()  # for multi-gpu training

        parameters_to_train = list(model.parameters())

        optimizer = optim.Adam(parameters_to_train, args.learning_rate)

        # if args.load_weights_dir is not None:
        #     model, optimizer = load_model(model, optimizer)
        print("Training Dataset:\n ", args.data)
        print("Training model named:\n ", args.arch)
        print("Batchsize:\n ", args.batch_size)
        print("Training is using:\n ", device)
        print("loss fuction :", args.criterion)
        print("Input:", args.input)


    output_directory = utils.get_output_directory(args)
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    train_csv = os.path.join(output_directory, 'train.csv')
    test_csv = os.path.join(output_directory, 'test.csv')
    best_txt = os.path.join(output_directory, 'best.txt')
    resume = ''
    # create new csv files with only header
    if not resume:
        with open(train_csv, 'w') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
        with open(test_csv, 'w') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()


    for epoch in range(args.epochs):
        # tensor = None
        train(train_loader, model, criterion, optimizer, epoch, tensor)  # train for one epoch #TODO:开始训练
        result,  img_merge = validate(val_loader, model, criterion, epoch, tensor)  # evaluate on validation set

        # remember best rmse and save checkpoint
        is_best = result.rmse < best_result.rmse
        if is_best:
            best_result = result
            with open(best_txt, 'w') as txtfile:
                txtfile.write(
                    "epoch={}\nmae={:.3f}\nrmse={:.3f}\nmre={:.3f}\ndelta1={:.3f}\nt_gpu={:.4f}\n".
                    format(epoch, result.mae, result.rmse, result.mre,  result.delta1,
                           result.gpu_time))
            if img_merge is not None:
                img_filename = output_directory + '/comparison_best.png'
                utils.save_image(img_merge, img_filename)

        utils.save_checkpoint({
            'args': args,
            'epoch': epoch,
            'arch': args.arch,
            'model': model,
            'best_result': best_result,
            'optimizer': optimizer,
        }, is_best, epoch, output_directory, args.save_frequency)

def train(train_loader, model, criterion, optimizer, epoch, tensor):

    step = 0
    start_time = time.time()
    average_meter = AverageMeter()
    end = time.time()
    model.train()
    data_time = time.time() - end
    gpu_time = time.time() - end

    pbar = tqdm.tqdm(train_loader)
    pbar.set_description("Training Epoch_{}".format(epoch))

    for batch_idx, inputs in enumerate(pbar):

        outputs, losses = process_batch(inputs, criterion, model, tensor)
        optimizer.zero_grad()
        losses["loss"].backward()
        optimizer.step()
        # measure accuracy and record loss
        result = Result()
        # result.reset_eval_metrics()
        result.evaluate(outputs.data, inputs["gt_depth"].data)
        average_meter.update(result, gpu_time, data_time, 256)#TODO:更改图片大小
        # end = time.time()

        if (batch_idx + 1) % args.print_freq == 0:
            print('=> output: {}'.format(output_directory))
            print('Train Epoch: {0} [{1}/{2}]\t'
                  't_Data={data_time:.3f}({average.data_time:.3f}) '
                  't_GPU={gpu_time:.3f}({average.gpu_time:.3f})\n\t'
                  'RMSE={result.rmse:.2f}({average.rmse:.2f}) '
                  'MAE={result.mae:.2f}({average.mae:.2f}) '
                  'Delta1={result.delta1:.3f}({average.delta1:.3f}) '
                  'REL={result.mre:.3f}({average.mre:.3f}) '
                  'Lg10={result.lg10:.3f}({average.lg10:.3f}) '.format(
                epoch, batch_idx + 1, len(train_loader), data_time=data_time,
                gpu_time=gpu_time, result=result, average=average_meter.average()))

    #写入train.csv
    avg = average_meter.average()
    with open(train_csv, 'a') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        # writer.writerow({ 'mae': avg.mae, 'absrel': avg.absrel,'rmse': avg.rmse, 'mse': avg.mse,  'lg10': avg.lg10,
        #                       'delta1': avg.delta1, 'delta2': avg.delta2, 'delta3': avg.delta3,
        #                      'gpu_time': avg.gpu_time, 'data_time': avg.data_time})
        writer.writerow({'mae': avg.mae, 'mre': avg.mre, 'rmse': avg.rmse,
                         'delta1': avg.delta1, 'delta2': avg.delta2, 'delta3': avg.delta3})


def process_batch(inputs, criterion, model, tensor):
    for key, ipt in inputs.items():
        if key not in ["rgb"]:
            inputs[key] = ipt.cuda()

    losses = {}

    # d_net = unguided_net()
    # rsd = inputs["rgbd"]
    # rgb = rsd[:, :3, :, :]
    # sd = rsd[:, 3:, :, :]
    # c = (sd > 0).float()
    # equi_inputs = inputs["rgb"]
    # R, G, B = equi_inputs[:, 0, :, :], equi_inputs[:, 1, :, :], equi_inputs[:, 2, :, :]
    # gray = 0.2989 * R + 0.5870 * G + 0.1140 * B
    # gray = torch.unsqueeze(gray, 0)
    # gray = gray.permute(1, 0, 2, 3).cuda()
    # if model.training:
    #     tensor = torch.cat((tensor, tensor
    #                 ), 0)
    # tensor = tensor.cuda()
    # weight = tensor

    # sd, c = d_net(sd, c)

    rgb = inputs["normalized_rgb"]
    # outputs = model(rgb)
    if args.arch == 'transmodel2':
        if model.training:
            for i in range(int(math.log(args.batch_size, 2))):
                tensor = torch.cat((tensor, tensor), 0)
        outputs = model(rgb, tensor)
    else:
        outputs = model(rgb)# 网络的输入是rgb, 这里进入网络前还是正常的input

    # gt = inputs["gt_depth"] * inputs["val_mask"]
    # pred = outputs * inputs["val_mask"]
    # outputs = outputs * inputs["val_mask"]

    gt = inputs["gt_depth"]
    pred = outputs
    outputs = outputs

    G_x, G_y = gradient(gt.float())
    p_x, p_y = gradient(pred)
    losses["loss"] = criterion(inputs["gt_depth"].float(), outputs) + \
                     criterion(G_x, p_x) + \
                     criterion(G_y, p_y)
    # losses["loss"] = criterion(inputs["gt_depth"].float() * inputs["val_mask"], outputs) + \
    #                                              criterion(G_x, p_x) + \
    #                                              criterion(G_y, p_y)
        # criterion[1](inputs["gt_depth"].float() * inputs["val_mask"], outputs)
        # +criterion[1](G_x, p_x) + criterion[1](G_y, p_y)
    # else:
    #     losses["loss"] = criterion[0](inputs["gt_depth"].float
    #                                    () * inputs["val_mask"], outputs) + \
    #                  criterion[0](G_x, p_x) + \
    #                  criterion[0](G_y, p_y)

    # outputs["pred_depth"] = pred[inputs["val_mask"]]

    return outputs, losses


def validate(val_loader, model, criterion, epoch, tensor):
        """Validate the model on the validation set
        """
        model.eval()
        average_meter = AverageMeter()
        end = time.time()
        # self.evaluator.reset_eval_metrics()
        pbar = tqdm.tqdm(val_loader)
        pbar.set_description("Validating Epoch_{}".format(epoch))
        with torch.no_grad():
            for i, inputs in enumerate(pbar):
                data_time = time.time() - end
                outputs, losses = process_batch(inputs, criterion, model, tensor)
                pred = outputs.detach()
                target = inputs["gt_depth"]
                # pred = outputs.detach() * inputs["val_mask"]
                # target = inputs["gt_depth"] * inputs["val_mask"]
                gpu_time = time.time() - end

                # measure accuracy and record loss
                result = Result()
                result.evaluate(pred, target)
                average_meter.update(result, gpu_time, data_time, 256)
                end = time.time()

                # rsd = inputs["rgbd"]
                # rgb = rsd[:, :3, :, :]
                # sd = rsd[:, 3:, :, :]
                skip = 50
                # img_merge = None
                if i == 0:
                    img_merge = utils.merge_into_row(inputs["rgb"], inputs["gt_depth"], pred)
                elif (i < 8 * skip) and (i % skip == 0):
                    row = utils.merge_into_row(inputs["rgb"], inputs["gt_depth"], pred)
                    img_merge = utils.add_row(img_merge, row)
                elif i == 8 * skip:
                    # = '/home/qy/PycharmProject/PanoFormer-main/img' #TODO:每个epoch输出一张测试图片
                    filename = output_directory + '/comparisons_' + str(i) + '.png'
                    utils.save_image(img_merge, filename)

                if (i + 1) % args.print_freq == 0:
                    print('Test: [{0}/{1}]\t'
                          't_GPU={gpu_time:.3f}({average.gpu_time:.3f})\n\t'
                          'RMSE={result.rmse:.2f}({average.rmse:.2f}) '
                          'MAE={result.mae:.2f}({average.mae:.2f}) '
                          'Delta1={result.delta1:.3f}({average.delta1:.3f}) '
                          'REL={result.mre:.3f}({average.mre:.3f}) '
                          'Lg10={result.lg10:.3f}({average.lg10:.3f}) '.format(
                        i + 1, len(val_loader), gpu_time=gpu_time, result=result, average=average_meter.average()))

            avg = average_meter.average()

            print('\n*\n'
                  'RMSE={average.rmse:.3f}\n'
                  'MAE={average.mae:.3f}\n'
                  'Delta1={average.delta1:.3f}\n'
                  'REL={average.mre:.3f}\n'
                  'Lg10={average.lg10:.3f}\n'
                  't_GPU={time:.3f}\n'.format(
                average=avg, time=avg.gpu_time))

            write_to_file = True
            if write_to_file:
                    # print(1111111111111111111111111111)
                    with open(test_csv, 'a') as csvfile:
                        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                        writer.writerow({'mae': avg.mae, 'mre': avg.mre, 'rmse': avg.rmse,
                                         'delta1': avg.delta1, 'delta2': avg.delta2, 'delta3': avg.delta3})
                        # writer.writerow({'mse': avg.mse, 'rmse': avg.rmse, 'absrel': avg.absrel, 'lg10': avg.lg10,
                        #                  'mae': avg.mae, 'delta1': avg.delta1, 'delta2': avg.delta2, 'delta3': avg.delta3,
                        #                  'data_time': avg.data_time, 'gpu_time': avg.gpu_time})
            return avg, img_merge


def test(val_loader, model, epoch, test_csv, arch, tensor):
    """Validate the model on the validation set
    """
    model.eval()
    average_meter = AverageMeter()
    end = time.time()
    # self.evaluator.reset_eval_metrics()
    pbar = tqdm.tqdm(val_loader)
    pbar.set_description("Validating Epoch_{}".format(epoch))
    with torch.no_grad():
        for i, inputs in enumerate(pbar):
            data_time = time.time() - end
            for key, ipt in inputs.items():
                if key not in ["rgb"]:
                    inputs[key] = ipt.cuda()

            rgb = inputs["normalized_rgb"]
            if arch != 'transmodel2':
                raise ValueError("Only transmodel2 is kept in this cleaned project.")
            if rgb.size(0) > tensor.size(0):
                for j in range(int(math.log(args.batch_size, 2))):
                    tensor = torch.cat((tensor, tensor), 0)
            outputs = model(rgb, tensor)

            pred = outputs.detach()
            target = inputs["gt_depth"]
            gpu_time = time.time() - end

            # measure accuracy and record loss
            result = Result()
            result.evaluate(pred, target)
            average_meter.update(result, gpu_time, data_time, 256)
            end = time.time()
            skip = 50
            # img_merge = None
            if i == 0:
                img_merge = utils.merge_into_row(inputs["rgb"], inputs["gt_depth"], pred)
            elif (i < 8 * skip) and (i % skip == 0):
                row = utils.merge_into_row(inputs["rgb"], inputs["gt_depth"], pred)
                img_merge = utils.add_row(img_merge, row)
            elif i == 8 * skip:
                # = '/home/qy/PycharmProject/PanoFormer-main/img' #TODO:每个epoch输出一张测试图片
                filename = output_directory + '/comparisons_' + str(i) + '.png'
                utils.save_image(img_merge, filename)

            if (i + 1) % args.print_freq == 0:
                print('Test: [{0}/{1}]\t'
                      't_GPU={gpu_time:.3f}({average.gpu_time:.3f})\n\t'
                      'RMSE={result.rmse:.2f}({average.rmse:.2f}) '
                      'MAE={result.mae:.2f}({average.mae:.2f}) '
                      'Delta1={result.delta1:.3f}({average.delta1:.3f}) '
                      'REL={result.mre:.3f}({average.mre:.3f}) '
                      'Lg10={result.lg10:.3f}({average.lg10:.3f}) '.format(
                    i + 1, len(val_loader), gpu_time=gpu_time, result=result, average=average_meter.average()))

        avg = average_meter.average()

        print('\n*\n'
              'RMSE={average.rmse:.3f}\n'
              'MAE={average.mae:.3f}\n'
              'Delta1={average.delta1:.3f}\n'
              'REL={average.mre:.3f}\n'
              'Lg10={average.lg10:.3f}\n'
              't_GPU={time:.3f}\n'.format(
            average=avg, time=avg.gpu_time))

        write_to_file = True
        if write_to_file:
            # print(1111111111111111111111111111)
            with open(test_csv, 'a') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writerow({'mae': avg.mae, 'mre': avg.mre, 'rmse': avg.rmse,
                                 'delta1': avg.delta1, 'delta2': avg.delta2, 'delta3': avg.delta3})
                # writer.writerow({'mse': avg.mse, 'rmse': avg.rmse, 'absrel': avg.absrel, 'lg10': avg.lg10,
                #                  'mae': avg.mae, 'delta1': avg.delta1, 'delta2': avg.delta2, 'delta3': avg.delta3,
                #                  'data_time': avg.data_time, 'gpu_time': avg.gpu_time})
        return avg, img_merge

def load_model(model, optimizer):
    args.load_weights_dir = os.path.expanduser(args.load_weights_dir)

    assert os.path.isdir(args.load_weights_dir), \
        "Cannot find folder {}".format(args.load_weights_dir)
    print("loading model from folder {}".format(args.load_weights_dir))

    path = os.path.join(args.load_weights_dir, "{}.pth".format("model"))
    model_dict = model.state_dict()
    pretrained_dict = torch.load(path)

    pretrained_dict.pop('input_proj.proj.0.weight')  # TODO:pop掉某一层
    pretrained_dict.pop('decoderlayer_0.blocks.0.norm1.weight')
    pretrained_dict.pop('decoderlayer_0.blocks.0.norm1.bias')
    pretrained_dict.pop('decoderlayer_0.blocks.0.dattn.q_proj.weight')
    pretrained_dict.pop('decoderlayer_0.blocks.0.dattn.q_proj.bias')


    # new_model_dict = {}
    # for k, v in model_dict.items():
    #     # newk = k[7:]
    #     newk = k
    #     new_model_dict[newk] = v

    # pretrained_dict = {k: v for k, v in pretrained_dict.items() if 'module.'+ k in model_dict}
    # pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in new_model_dict}
    # new_model_dict.update(pretrained_dict)
    # model.load_state_dict(new_model_dict, strict=False)
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)

    # new_model = model
    # new_model_state_dict = new_model.state_dict()
    # for name, param in pretrained_dict.items():
    #     if name in new_model_state_dict:
    #         new_model_state_dict[name].copy_(param)
    #
    # optimizer = optim.Adam(new_model.parameters(), args.learning_rate)


    # loading adam state
    optimizer_load_path = os.path.join(args.load_weights_dir, "adam.pth")
    if os.path.isfile(optimizer_load_path):
        print("Loading Adam weights")
        optimizer_dict = torch.load(optimizer_load_path)
        # a = optimizer_dict['state']
        # optimizer_dict['state'].pop(0)
        # a = optimizer_dict['param_groups']
        # a[0].update({'maximize': False, 'foreach': None, 'capturable':False, 'differentiable':False, 'fused':None})

        # optimizer.load_state_dict(optimizer_dict)

    else:
        print("Cannot find Adam weights so Adam is randomly initialized")

    return model, optimizer





if __name__ == '__main__':
     main()
