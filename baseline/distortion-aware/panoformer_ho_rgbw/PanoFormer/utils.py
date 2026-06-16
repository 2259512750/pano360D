import numpy as np
import torch
from matplotlib import pyplot as plt
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn
import SimpleITK as sitk
from PIL import Image
import os
import shutil
import cv2
from thop import profile

def cal_params_flops(model, size):
    #计算给定模型在特定输入大小下的计算量（FLOPS）和参数量，并记录相关信息
    input = torch.randn(2, 3, size, size*2).cuda()
    input2 = torch.randn(2, 1, size, size * 2).cuda()
    flops, params = profile(model, inputs=(input, input2))
    print('flops', flops/1e9)			## 打印计算量
    print('params', params/1e6)			## 打印参数量

    total = sum(p.numel() for p in model.parameters())
    print("Total params: %.2fM" % (total/1e6))
    # logger.info(f'flops: {flops/1e9}, params: {params/1e6}, Total params: : {total/1e6:.4f}')
class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum()>0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif pred.sum() > 0 and gt.sum()==0:
        return 1, 0
    else:
        return 0, 0


def test_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                outputs = net(input)
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                prediction[ind] = pred
    else:
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))

    if test_save_path is not None:
        img_itk = sitk.GetImageFromArray(image.astype(np.float32))
        prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
        lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
        img_itk.SetSpacing((1, 1, z_spacing))
        prd_itk.SetSpacing((1, 1, z_spacing))
        lab_itk.SetSpacing((1, 1, z_spacing))
        sitk.WriteImage(prd_itk, test_save_path + '/'+case + "_pred.nii.gz")
        sitk.WriteImage(img_itk, test_save_path + '/'+ case + "_img.nii.gz")
        sitk.WriteImage(lab_itk, test_save_path + '/'+ case + "_gt.nii.gz")
    return metric_list


#TODO:添加输出测试图片
cmap = plt.cm.viridis

def colored_depthmap(depth, d_min=None, d_max=None):
    if d_min is None:
        d_min = np.min(depth)
    if d_max is None:
        d_max = np.max(depth)
    depth_relative = (depth - d_min) / (d_max - d_min)
    return 255 * cmap(depth_relative)[:,:,:3] # H, W, C
def merge_into_row(input, depth_target, depth_pred):
    rgb = input[0]
    rgb = torch.unsqueeze(rgb, 0)
    rgb = 255 * np.transpose(np.squeeze(rgb.cpu().numpy()), (1, 2, 0))  # H, W, C
    depth_target = depth_target[0]
    depth_target = torch.unsqueeze(depth_target, 0)
    depth_target_cpu = np.squeeze(depth_target.cpu().numpy())
    depth_pred = depth_pred[0]
    depth_pred = torch.unsqueeze(depth_pred, 0)
    depth_pred_cpu = np.squeeze(depth_pred.data.cpu().numpy())

    mask = depth_target_cpu > 0
    mask1 = mask
    a = mask.shape[1]
    for i in range(mask.shape[1]):
        flag = False
        for j in range(1, mask.shape[0] + 1):
            if not mask[mask.shape[0] - j, i] and not flag:
                flag = True
            if flag:
                mask[mask.shape[0] - j, i] = False
    for i in range(mask.shape[1]):
        flag = False
        for j in range(1, mask.shape[0]):
            if mask[j, i] and not flag:
                flag = True
                mask[j, i] = False
    #
    depth_target_cpu = depth_target_cpu * mask
    depth_target_cpu[depth_target_cpu <= 0] = 0
    depth = cv2.normalize(depth_target_cpu.clip(0, 80), None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX,
                          dtype=cv2.CV_8UC3)
    depth_color = cv2.applyColorMap(depth, cv2.COLORMAP_JET)
    depth_color[depth == 0] = [255, 255, 255]
    depth_target_cpu = depth_color
    # cv2.imshow('de', depth_color)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    depth_pred_cpu = depth_pred_cpu * mask
    depth_pred_cpu[depth_pred_cpu <= 0] = 0
    depth_pred_cpu = cv2.normalize(depth_pred_cpu.clip(0, 80), None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX,
                                   dtype=cv2.CV_8UC3)
    depth_color1 = cv2.applyColorMap(depth_pred_cpu, cv2.COLORMAP_JET)
    depth_color1[depth == 0] = [255, 255, 255]
    depth_pred_cpu = depth_color1
    # cv2.imshow('de', depth_color1)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    rgb = rgb.astype(np.uint8)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    img_merge = np.hstack([rgb, depth_target_cpu, depth_pred_cpu])


    # rgb = input[0]
    # rgb = torch.unsqueeze(rgb, 0)
    # rgb = 255 * np.transpose(np.squeeze(rgb.cpu().numpy()), (1, 2, 0))  # H, W, C
    # depth_target = depth_target[0]
    # depth_target = torch.unsqueeze(depth_target, 0)
    # depth_target_cpu = np.squeeze(depth_target.cpu().numpy())
    # depth_pred = depth_pred[0]
    # depth_pred = torch.unsqueeze(depth_pred, 0)
    # depth_pred_cpu = np.squeeze(depth_pred.data.cpu().numpy())

    # mask = depth_target_cpu > 0
    # mask1 = mask
    # a = mask.shape[1]
    # for i in range(mask.shape[1]):
    #     flag = False
    #     for j in range(1, mask.shape[0] + 1):
    #         if not mask[mask.shape[0] - j, i] and not  flag:
    #             flag = True
    #         if flag:
    #             mask[mask.shape[0] - j, i] = False
    # for i in range(mask.shape[1]):
    #     flag = False
    #     for j in range(1, mask.shape[0]):
    #         if mask[j, i] and not flag:
    #             flag = True
    #             mask[j, i] = False
    # #
    # depth_target_cpu = depth_target_cpu * mask
    # depth_target_cpu[depth_target_cpu<=0] = 0
    # depth = cv2.normalize(depth_target_cpu.clip(0, 80), None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
    # depth_color = cv2.applyColorMap(depth, cv2.COLORMAP_JET)
    # depth_color[depth==0]=[255,255,255]
    # depth_target_cpu = depth_color
    # # cv2.imshow('de', depth_color)
    # # cv2.waitKey(0)
    # # cv2.destroyAllWindows()
    #
    # depth_pred_cpu = depth_pred_cpu * mask
    # depth_pred_cpu[depth_pred_cpu <= 0] = 0
    # depth_pred_cpu = cv2.normalize(depth_pred_cpu.clip(0, 80), None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX,
    #                       dtype=cv2.CV_8UC3)
    # depth_color1 = cv2.applyColorMap(depth_pred_cpu, cv2.COLORMAP_JET)
    # depth_color1[depth == 0] = [255, 255, 255]
    # depth_pred_cpu = depth_color1
    # # cv2.imshow('de', depth_color1)
    # # cv2.waitKey(0)
    # # cv2.destroyAllWindows()
    #
    #
    # img_merge = np.hstack([rgb, depth_target_cpu, depth_pred_cpu])



    # d_min = min(np.min(depth_target_cpu), np.min(depth_pred_cpu))
    # d_max = max(np.max(depth_target_cpu), np.max(depth_pred_cpu))
    # depth_target_col = (depth_target_cpu -d_min) /(d_max - d_min)
    # depth_pred_col = (depth_pred_cpu - d_min) / (d_max - d_min)

    # depth_target_col = cv2.applyColorMap(cv2.convertScaleAbs(depth_target_col, alpha=15), cv2.COLORMAP_JET)
    # depth_pred_col = cv2.applyColorMap((depth_pred_col * 255).astype(np.uint8), cv2.COLORMAP_JET)


    # depth_target_col = colored_depthmap(depth_target_cpu, d_min, d_max)
    # depth_pred_col = colored_depthmap(depth_pred_cpu, d_min, d_max)

    # depth_target_col[a==0] = [255, 255, 255]
    # # depth_pred_col = cv2.applyColorMap(depth_pred_cpu, cv2.COLORMAP_JET)
    # img_merge = np.hstack([rgb, depth_target_col, depth_pred_col])

    return img_merge
# def merge_into_row(input, depth_target, depth_pred):
#     rgb = input[0]
#     rgb = torch.unsqueeze(rgb, 0)
#     rgb = 255 * np.transpose(np.squeeze(rgb.cpu().numpy()), (1, 2, 0))  # H, W, C
#
#     depth_target = depth_target[0]
#     depth_target = torch.unsqueeze(depth_target, 0)
#     depth_target_cpu = np.squeeze(depth_target.cpu().numpy())
#
#
#     depth_target_cpu[depth_target_cpu < 0] = 0
#     a = depth_target_cpu
#     depth_target_cpu = cv2.normalize(depth_target_cpu, None, 0, 255, cv2.NORM_MINMAX)
#     # depth_target_cpu = np.array(depth_target ;_cpu, dtype='uint8')
#     depth_target_cpu = cv2.applyColorMap(cv2.convertScaleAbs(depth_target_cpu, alpha=15), cv2.COLORMAP_JET)
#     depth_target_cpu[a == 0] = [255, 255, 255]
#     # cv2.imshow('de', depth_target_cpu)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()
#
#
#     depth_pred = depth_pred[0]
#     depth_pred = torch.unsqueeze(depth_pred, 0)
#     depth_pred_cpu = np.squeeze(depth_pred.data.cpu().numpy())
#     b = depth_pred_cpu
#     depth_pred_cpu = cv2.applyColorMap(cv2.convertScaleAbs(depth_pred_cpu, alpha=15), cv2.COLORMAP_JET)
#     depth_pred_cpu[b == 0.1] = [255, 255, 255]
#     # cv2.imshow('de', depth_pred_cpu)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()
#     img_merge = np.hstack([rgb, depth_target_cpu, depth_pred_cpu])
#
#     # cv2.imshow('de', depth_pred_cpu)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()
#
#     # d_min = min(np.min(depth_target_cpu), np.min(depth_pred_cpu))
#     # d_max = max(np.max(depth_target_cpu), np.max(depth_pred_cpu))
#     # depth_target_col = colored_depthmap(depth_target_cpu, d_min, d_max)
#     # depth_pred_col = colored_depthmap(depth_pred_cpu, d_min, d_max)
#     # img_merge = np.hstack([rgb, depth_target_col, depth_pred_col])
#
#     # depth_target_cpu = cv2.applyColorMap(cv2.convertScaleAbs(depth_target_cpu, alpha=15), cv2.COLORMAP_HOT)
#     # depth_pred_cpu = cv2.applyColorMap(cv2.convertScaleAbs(depth_pred_cpu, alpha=15), cv2.COLORMAP_HOT)
#     # img_merge = np.hstack([rgb, depth_target_cpu, depth_pred_cpu])
#
#
#     return img_merge

def merge_into_row_with_gt(input, depth_input, depth_target, depth_pred):
    rgb = 255 * np.transpose(np.squeeze(input.cpu().numpy()), (1, 2, 0))  # H, W, C
    depth_input_cpu = np.squeeze(depth_input.cpu().numpy())
    depth_target_cpu = np.squeeze(depth_target.cpu().numpy())
    depth_pred_cpu = np.squeeze(depth_pred.data.cpu().numpy())

    d_min = min(np.min(depth_input_cpu), np.min(depth_target_cpu), np.min(depth_pred_cpu))
    d_max = max(np.max(depth_input_cpu), np.max(depth_target_cpu), np.max(depth_pred_cpu))
    depth_input_col = colored_depthmap(depth_input_cpu, d_min, d_max)
    depth_target_col = colored_depthmap(depth_target_cpu, d_min, d_max)
    depth_pred_col = colored_depthmap(depth_pred_cpu, d_min, d_max)

    img_merge = np.hstack([rgb, depth_input_col, depth_target_col, depth_pred_col])

    return img_merge


def add_row(img_merge, row):
    return np.vstack([img_merge, row])


def save_image(img_merge, filename):
    img_merge = img_merge
    # cv2.imwrite(filename, img_merge)
    # img_merge = Image.fromarray(img_merge.astype('uint8'))
    # img_merge.save(filename)


def save_checkpoint(state, epoch, output_directory, print_freq):
    checkpoint_filename = os.path.join(output_directory, 'checkpoint-' + str(epoch) + '.pth.tar')
    if (epoch % print_freq == 0):
        torch.save(state, checkpoint_filename)
    # checkpoint_filename = os.path.join(output_directory, 'checkpoint-' + str(epoch) + '.pth.tar')
    # torch.save(state, checkpoint_filename)
    # if is_best:
    #     best_filename = os.path.join(output_directory, 'model_best.pth.tar')
    #     shutil.copyfile(checkpoint_filename, best_filename)
    # if epoch > 0:
    #     prev_checkpoint_filename = os.path.join(output_directory, 'checkpoint-' + str(epoch - 1) + '.pth.tar')
    #     if os.path.exists(prev_checkpoint_filename):
    #         os.remove(prev_checkpoint_filename)

    # checkpoint_filename = os.path.join(output_directory, 'checkpoint-' + str(epoch) + '.pth.tar')
    # if (epoch % print_freq == 0) or is_best:
    #     torch.save(state, checkpoint_filename)
    # if is_best:
    #     best_filename = os.path.join(output_directory, 'model_best.pth.tar')
    #     shutil.copyfile(checkpoint_filename, best_filename)
    # if epoch > 0:
    # # if (epoch > 0) and (epoch % print_freq == 0):
    #     #     prev_checkpoint_filename = os.path.join(output_directory, 'checkpoint-' + str(epoch - 1) + '.pth.tar')
    #     prev_checkpoint_filename = os.path.join(output_directory, 'checkpoint-' + str(epoch - print_freq) + '.pth.tar')
    #     if os.path.exists(prev_checkpoint_filename):
    #         os.remove(prev_checkpoint_filename)


def adjust_learning_rate(optimizer, epoch, lr_init, lr_decay_step):
    """Sets the learning rate to the initial LR decayed by 10 every 5 epochs"""
    lr = lr_init * (0.1 ** (epoch // lr_decay_step))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def get_output_directory(args):  # TODO:输出路径和名称
    output_directory = os.path.join('results',
                                    '{}.arch={}.epoch={}.bs={}.input={}'.
                                    format(args.data, \
                                           args.arch, args.epochs, args.batch_size, args.input))
    return output_directory


def coords2uv(coords, w, h):
    uv = np.zeros_like(coords, dtype=np.float32)
    middleX = w/2 + 0.5
    middleY = h/2 + 0.5
    uv[..., 0] = (coords[..., 0] - middleX) / w * 2 * np.pi
    uv[..., 1] = (coords[..., 1] - middleY) / h * np.pi
    return uv

def uv2xyz(uv):
    xyz = np.zeros((uv.shape[0], 3), dtype=np.float32)
    xyz[:, 0] = np.multiply(np.cos(uv[:, 1]), np.sin(uv[:, 0]))
    xyz[:, 1] = np.multiply(np.cos(uv[:, 1]), np.cos(uv[:, 0]))
    xyz[:, 2] = np.sin(uv[:, 1])
    return xyz







