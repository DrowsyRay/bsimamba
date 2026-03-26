import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import glob
import logging
import os
import random
import torch
from dataset import DatasetImageMaskContourDist
from losses import LossBsiNet
from models import BsiNet
# from bsi_mamba import BsiMamba
# from bsi_mamba_hybrid import BsiMambaHybrid
from bsi_cnnmamba import BsiMambaParallel
from tensorboardX import SummaryWriter
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import visualize, create_train_arg_parser,evaluate
# from torchsummary import summary
from sklearn.model_selection import train_test_split

def define_loss(loss_type, weights=[1, 1, 1]):

    criterion = LossBsiNet(weights)
    return criterion


def build_model(model_type):
    # 直接砍掉所有 if 判断，强行只返回你的 BsiMamba！
    print("🚀 正在强行启动 BsiMamba 专属训练模式...")
    model = BsiMambaParallel(num_classes=2)
    return model


# def train_model(model, targets, model_type, criterion, optimizer):
#
#     if model_type == "bsinet":
#
#         optimizer.zero_grad()
#
#         with torch.set_grad_enabled(True):
#             outputs = model(inputs)
#             loss = criterion(
#                 outputs[0], outputs[1], outputs[2], targets[0], targets[1], targets[2]
#             )
#             loss.backward()
#             optimizer.step()
#
#     return loss

def train_model(model, targets, model_type, criterion, optimizer):
    # 砍掉 if 判断，直接执行前向传播和反向传播！
    optimizer.zero_grad()

    with torch.set_grad_enabled(True):
        outputs = model(inputs) # 注意：这里的 inputs 是直接调用了外部循环里的变量
        loss = criterion(
            outputs[0], outputs[1], outputs[2], targets[0], targets[1], targets[2]
        )
        loss.backward()
        optimizer.step()

    return loss


if __name__ == "__main__":

    args = create_train_arg_parser().parse_args()

# 源代码
    args.distance_type = 'dist_contour_tif'
   # args.pretrained_model_path = './best_merge_model_article/85.pt'

    args.use_pretrained = True  # 告诉代码要加载预训练模型
    args.pretrained_model_path = './model_cnnmamba/50.pt'  # 告诉代码接力棒在哪里
    args.num_epochs = 100  # 告诉代码接力之后还要再跑多少轮

    args.train_path = './train/image/'
    # args.val_path = './XJ_goole/test/image/'
    # args.model_type = 'bsinet'

    # 原始的bsimamba的300pt。
    # args.save_path = './model'

    # 模型保存路径
    args.save_path = 'model_cnnmamba_w155'
    os.makedirs(args.save_path, exist_ok=True)  # 这一行极其重要！让 Python 自动创建这两个嵌套文件夹

    CUDA_SELECT = "cuda:{}".format(args.cuda_no)
    log_path = args.save_path + "/summary"
    writer = SummaryWriter(log_dir=log_path)

    logging.basicConfig(
        # filename="".format(args.object_type),
        # filename="train.log",
        filename=os.path.join(args.save_path, "train_parallel.log"),
        filemode="a",
        format="%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M",
        level=logging.INFO,
    )
    logging.info("")

    # train_file_names = glob.glob(os.path.join(args.train_path, "*.tif"))
    # random.shuffle(train_file_names)
    # val_file_names = glob.glob(os.path.join(args.val_path, "*.tif"))

    train_file_names = glob.glob(os.path.join(args.train_path, "*.tif"))

    # 新增：添加以下4行调试代码
    # print("===== 调试信息 =====")
    # print("命令行传入的train_path：", args.train_path)  # 看命令行传的路径是否生效
    # print("拼接后的完整路径模板：", os.path.join(args.train_path, "*.tif"))  # 看拼接后的路径
    # print("找到的.tif文件数量：", len(train_file_names))  # 看实际找到多少文件
    # print("====================")

    random.shuffle(train_file_names)

    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in train_file_names]
    train_file, val_file = train_test_split(img_ids, test_size=0.2, random_state=41)

    device = torch.device(CUDA_SELECT if torch.cuda.is_available() else "cpu")
    print(device)
    model = build_model(args.model_type)

    if torch.cuda.device_count() > 0:           #本来是0
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)

    model = model.to(device)
  #  summary(model, input_size=(3, 256, 256))

    epoch_start = "0"
    if args.use_pretrained:
        print("Loading Model {}".format(os.path.basename(args.pretrained_model_path)))
        model.load_state_dict(torch.load(args.pretrained_model_path))            #加了False
        epoch_start = os.path.basename(args.pretrained_model_path).split(".")[0]
        print(epoch_start)
    print('train',args.use_pretrained)
    trainLoader = DataLoader(
        DatasetImageMaskContourDist(args.train_path,train_file, args.distance_type),
        batch_size=args.batch_size,drop_last=False,  shuffle=True
    )
    devLoader = DataLoader(
        DatasetImageMaskContourDist(args.train_path,val_file, args.distance_type),drop_last=True,
    )
    displayLoader = DataLoader(
        DatasetImageMaskContourDist(args.train_path,val_file, args.distance_type),
        batch_size=args.val_batch_size,drop_last=True, shuffle=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
  #  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, int(1e10), eta_min=1e-5)
   # scheduler = optim.lr_scheduler.StepLR(optimizer, 50, 0.1)    #新加的
    criterion = define_loss(args.model_type)


    for epoch in tqdm(
        range(int(epoch_start) + 1, int(epoch_start) + 1 + args.num_epochs)
    ):

        global_step = epoch * len(trainLoader)
        running_loss = 0.0

        for i, (img_file_name, inputs, targets1, targets2,targets3) in enumerate(
            tqdm(trainLoader)
        ):

            model.train()

            inputs = inputs.to(device)
            targets1 = targets1.to(device)
            targets2 = targets2.to(device)
            targets3 = targets3.to(device)

            targets = [targets1, targets2,targets3]


            loss = train_model(model, targets, args.model_type, criterion, optimizer)

            writer.add_scalar("loss", loss.item(), epoch)

            running_loss += loss.item() * inputs.size(0)
        scheduler.step()

        epoch_loss = running_loss / len(train_file_names)
        print(epoch_loss)

        if epoch % 1 == 0:

            dev_loss, dev_time = evaluate(device, epoch, model, devLoader, writer)
            writer.add_scalar("loss_valid", dev_loss, epoch)
            visualize(device, epoch, model, displayLoader, writer, args.val_batch_size)
            print("Global Loss:{} Val Loss:{}".format(epoch_loss, dev_loss))
            logging.info("epoch:{} train_loss:{} val_loss:{}".format(epoch, epoch_loss, dev_loss))
        else:
            print("Global Loss:{} ".format(epoch_loss))
            logging.info("epoch:{} train_loss:{} ".format(epoch, epoch_loss))

        # logging.info("epoch:{} train_loss:{} ".format(epoch, epoch_loss))
        if epoch % 5 == 0:
            torch.save(
                model.state_dict(), os.path.join(args.save_path, str(epoch) + ".pt")
            )


