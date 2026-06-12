from __future__ import absolute_import, division, print_function

import argparse
import os
import yaml

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='/workspace/ywz/pano360D/configs/train_matterport3d/b5_matterport3d.yaml')
    parser.add_argument('--name', default=None)
    parser.add_argument('--gpu', default='2,3')
    parser.add_argument('--resume', default=None, type=str, help='Path to weights folder to resume')
    parser.add_argument('--finetune', default=None, type=str, help='Path to folder to FINE-TUNE (loads ONLY model weights, starts from epoch 0)')
    args = parser.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    if args.resume and args.finetune:
        raise ValueError("You cannot use --resume and --finetune at the same time!")

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print('config loaded....')

    if args.resume is not None:
        config['load_weights_dir'] = args.resume
        config['resume_training'] = True
        print(f"=> [System] Will RESUME training from: {args.resume}")
    elif args.finetune is not None:
        config['load_weights_dir'] = args.finetune
        config['resume_training'] = False
        print(f"=> [System] Will FINE-TUNE from pretrained weights: {args.finetune}")

    save_name = args.name
    if save_name is None:
        save_name = '_' + os.path.splitext(os.path.basename(args.config))[0]

    save_name = os.path.normpath(os.path.expanduser(save_name))
    if os.path.basename(save_name) == "best":
        print(f"=> [System] --name points to a best checkpoint folder; using parent experiment dir: {os.path.dirname(save_name)}")
        save_name = os.path.dirname(save_name)

    if os.path.isabs(save_name) or save_name.startswith(("./", "../", "tmp/")):
        save_path = save_name
    else:
        save_path = os.path.join('./tmp', save_name)

    from trainer import Trainer
    trainer = Trainer(config, save_path)
    trainer.train()
