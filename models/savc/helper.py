# import new Network name here and add in model_class args
from .Network import MYNET
from utils import *
import time
from tqdm import tqdm
import torch
from torch import nn
import torch.nn.functional as F

from losses import SupContrastive


def base_train(model, trainloader, criterion, optimizer, scheduler, epoch, transform, args):
    tl = Averager()
    tl_joint = Averager()
    tl_moco = Averager()
    tl_moco_global = Averager()
    tl_moco_small = Averager()
    ta = Averager()
    model = model.train()
    tqdm_gen = tqdm(trainloader)
    for i, batch in enumerate(trainloader, 1):
        data, single_labels = [_ for _ in batch]
        b, c, h, w = data[1].shape
        original = data[0].cuda(non_blocking=True)
        data[1] = data[1].cuda(non_blocking=True)
        data[2] = data[2].cuda(non_blocking=True)
        single_labels = single_labels.cuda(non_blocking=True)
        if len(args.num_crops) > 1:
            data_small = data[args.num_crops[0]+1].unsqueeze(1)
            for j in range(1, args.num_crops[1]):
                data_small = torch.cat((data_small, data[j+args.num_crops[0]+1].unsqueeze(1)), dim=1)
            data_small = data_small.view(-1, c, args.size_crops[1], args.size_crops[1]).cuda(non_blocking=True)
        else:
            data_small = None
        
        data_classify = transform(original)    
        data_query = transform(data[1])
        data_key = transform(data[2])
        data_small = transform(data_small)
        m = data_query.size()[0] // b
        joint_labels = torch.stack([single_labels*m+ii for ii in range(m)], 1).view(-1)
        
        joint_preds, output_global, output_small, target_global, target_small = model(im_cla=data_classify, im_q=data_query, im_k=data_key, labels=joint_labels, im_q_small=data_small)
        loss_moco_global = criterion(output_global, target_global)
        loss_moco_small = criterion(output_small, target_small)
        loss_moco = args.alpha * loss_moco_global + args.beta * loss_moco_small

        joint_preds = joint_preds[:, :args.base_class*m]
        joint_loss = F.cross_entropy(joint_preds, joint_labels)

        agg_preds = 0
        for i in range(m):
            agg_preds = agg_preds + joint_preds[i::m, i::m] / m

        loss = joint_loss + loss_moco
        total_loss = loss
        
        acc = count_acc(agg_preds, single_labels)

        lrc = scheduler.get_last_lr()[0]
        print('Session 0, epo {}, lrc={:.4f},total loss={:.4f} acc={:.4f}'.format(epoch, lrc, total_loss.item(), acc))
        tl.add(total_loss.item())
        tl_joint.add(joint_loss.item())
        tl_moco_global.add(loss_moco_global.item())
        tl_moco_small.add(loss_moco_small.item())
        tl_moco.add(loss_moco.item())
        ta.add(acc)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    tl = tl.item()
    ta = ta.item()
    tl_joint = tl_joint.item()
    tl_moco = tl_moco.item()
    tl_moco_global = tl_moco_global.item()
    tl_moco_small = tl_moco_small.item()
    return tl, tl_joint, tl_moco, tl_moco_global, tl_moco_small, ta


def replace_base_fc(trainset, test_transform, data_transform, model, args):
    # replace fc.weight with the embedding average of train data
    model = model.eval()

    trainloader = torch.utils.data.DataLoader(dataset=trainset, batch_size=128,
                                              num_workers=8, pin_memory=True, shuffle=False)
    trainloader.dataset.transform = test_transform
    embedding_list = []
    label_list = []
    # data_list=[]
    with torch.no_grad():
        for i, batch in enumerate(trainloader):
            data, label = [_.cuda() for _ in batch]
            b = data.size()[0]
            data = data_transform(data)
            m = data.size()[0] // b
            labels = torch.stack([label*m+ii for ii in range(m)], 1).view(-1)
            model.mode = 'encoder'
            embedding = model(data)

            embedding_list.append(embedding.cpu())
            label_list.append(labels.cpu())
    embedding_list = torch.cat(embedding_list, dim=0)
    label_list = torch.cat(label_list, dim=0)

    proto_list = []

    for class_index in range(args.base_class*m):
        data_index = (label_list == class_index).nonzero()
        embedding_this = embedding_list[data_index.squeeze(-1)]
        embedding_this = embedding_this.mean(0)
        proto_list.append(embedding_this)

    proto_list = torch.stack(proto_list, dim=0)

    model.fc.weight.data[:args.base_class*m] = proto_list

    return model


def update_fc_ft(trainloader, data_transform, model, m, session, args):
    # incremental finetuning
    old_class = args.base_class + args.way * (session - 1)
    new_class = args.base_class + args.way * session 
    new_fc = nn.Parameter(
        torch.rand(args.way*m, model.num_features, device="cuda"),
        requires_grad=True)
    new_fc.data.copy_(model.fc.weight[old_class*m : new_class*m, :].data)
    
    if args.dataset == 'mini_imagenet':
        optimizer = torch.optim.SGD([{'params': new_fc, 'lr': args.lr_new},
                                     {'params': model.encoder_q.fc.parameters(), 'lr': 0.05*args.lr_new},
                                     {'params': model.encoder_q.layer4.parameters(), 'lr': 0.001*args.lr_new},],
                                    momentum=0.9, dampening=0.9, weight_decay=0)
        
    if args.dataset == 'cub200':
        optimizer = torch.optim.SGD([{'params': new_fc, 'lr': args.lr_new}],
                                    momentum=0.9, dampening=0.9, weight_decay=0)
        
    elif args.dataset == 'cifar100':
        optimizer = torch.optim.Adam([{'params': new_fc, 'lr': args.lr_new},
                                      {'params': model.encoder_q.fc.parameters(), 'lr': 0.01*args.lr_new},
                                      {'params': model.encoder_q.layer3.parameters(), 'lr':0.02*args.lr_new}],
                                      weight_decay=0)
        
    criterion = SupContrastive().cuda() 

    with torch.enable_grad():
        for epoch in range(args.epochs_new):
            for batch in trainloader:
                data, single_labels = [_ for _ in batch]
                b, c, h, w = data[1].shape
                origin = data[0].cuda(non_blocking=True)
                data[1] = data[1].cuda(non_blocking=True)
                data[2] = data[2].cuda(non_blocking=True)
                single_labels = single_labels.cuda(non_blocking=True)
                if len(args.num_crops) > 1:
                    data_small = data[args.num_crops[0]+1].unsqueeze(1)
                    for j in range(1, args.num_crops[1]):
                        data_small = torch.cat((data_small, data[j+args.num_crops[0]+1].unsqueeze(1)), dim=1)
                    data_small = data_small.view(-1, c, args.size_crops[1], args.size_crops[1]).cuda(non_blocking=True)
                else:
                    data_small = None
            data_classify = data_transform(origin)    
            data_query = data_transform(data[1])
            data_key = data_transform(data[2])
            data_small = data_transform(data_small)
            joint_labels = torch.stack([single_labels*m+ii for ii in range(m)], 1).view(-1)
            
            old_fc = model.fc.weight[:old_class*m, :].clone().detach()    
            fc = torch.cat([old_fc, new_fc], dim=0)
            features, _ = model.encode_q(data_classify)
            features.detach()
            logits = model.get_logits(features,fc)
            joint_loss = F.cross_entropy(logits, joint_labels)
            _, output_global, output_small, target_global, target_small = model(im_cla=data_classify, im_q=data_query, im_k=data_key, labels=joint_labels, im_q_small=data_small, base_sess=False, last_epochs_new=(epoch==args.epochs_new-1))
            loss_moco_global = criterion(output_global, target_global)
            loss_moco_small = criterion(output_small, target_small)
            loss_moco = args.alpha * loss_moco_global + args.beta * loss_moco_small 
            loss = joint_loss + loss_moco         
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.fc.weight.data[old_class*m : new_class*m, :].copy_(new_fc.data)

def test(model, testloader, epoch, transform, args, session):
    test_class = args.base_class + session * args.way
    model = model.eval()
    vl = Averager()
    va = Averager()
    total_images = 0
    total_time = 0.0
    
    with torch.no_grad():
        tqdm_gen = tqdm(testloader)
        for i, batch in enumerate(tqdm_gen, 1):
            data, test_label = [_.cuda() for _ in batch]
            b = data.size()[0]
            total_images += b
            
            # 测量单次推理时间
            torch.cuda.synchronize()
            start_time = time.time()
            
            data = transform(data)
            m = data.size()[0] // b
            joint_preds = model(data)
            
            torch.cuda.synchronize()
            elapsed_time = time.time() - start_time
            total_time += elapsed_time
            
            joint_preds = joint_preds[:, :test_class*m]
            
            agg_preds = 0
            for j in range(m):
                agg_preds = agg_preds + joint_preds[j::m, j::m] / m
            
            loss = F.cross_entropy(agg_preds, test_label)
            acc = count_acc(agg_preds, test_label)

            vl.add(loss.item())
            va.add(acc)

        vl = vl.item()
        va = va.item()
    
    # 计算推理速度
    fps = total_images / total_time if total_time > 0 else 0
    avg_latency = (total_time / total_images * 1000) if total_images > 0 else 0  # ms per image
    
    print('epo {}, test, loss={:.4f} acc={:.4f}'.format(epoch, vl, va))
    print(f'  Inference Speed: {fps:.2f} images/sec')
    print(f'  Average Latency: {avg_latency:.2f} ms/image')
    print(f'  Total Images: {total_images}, Total Time: {total_time:.4f} sec')

    return vl,va


def test_detail(model, testloader, transform, args, session):
    """Detailed per-session evaluation for old/new class analysis.

    Returns a dict with overall / old(base) / new(cumulative & current-session)
    accuracy, harmonic mean, and base<->new confusion rates.
    All metrics are count-based (exact), not batch-averaged.
    """
    test_class = args.base_class + session * args.way
    model = model.eval()

    n_all, c_all = 0, 0
    n_old, c_old = 0, 0
    n_cum, c_cum = 0, 0   # cumulative new classes: [base_class, test_class)
    n_cur, c_cur = 0, 0   # current session classes: [test_class - way, test_class)
    new_as_base = 0       # new-class sample misclassified into base classes
    old_as_new = 0        # old-class sample misclassified into new classes

    with torch.no_grad():
        for batch in tqdm(testloader):
            data, test_label = [_.cuda() for _ in batch]
            b = data.size()[0]
            data = transform(data)
            m = data.size()[0] // b
            joint_preds = model(data)
            joint_preds = joint_preds[:, :test_class * m]

            agg_preds = 0
            for j in range(m):
                agg_preds = agg_preds + joint_preds[j::m, j::m] / m

            pred = agg_preds.argmax(1)
            old_mask = test_label < args.base_class
            cum_mask = test_label >= args.base_class

            c_all += (pred == test_label).sum().item()
            n_all += b

            if old_mask.any():
                c_old += (pred[old_mask] == test_label[old_mask]).sum().item()
                n_old += old_mask.sum().item()
                old_as_new += (pred[old_mask] >= args.base_class).sum().item()

            if session > 0:
                if cum_mask.any():
                    c_cum += (pred[cum_mask] == test_label[cum_mask]).sum().item()
                    n_cum += cum_mask.sum().item()
                    new_as_base += (pred[cum_mask] < args.base_class).sum().item()
                cur_mask = test_label >= (test_class - args.way)
                if cur_mask.any():
                    c_cur += (pred[cur_mask] == test_label[cur_mask]).sum().item()
                    n_cur += cur_mask.sum().item()

    def _acc(c, n):
        return c / n if n > 0 else None

    acc = _acc(c_all, n_all)
    acc_old = _acc(c_old, n_old)
    acc_cum = _acc(c_cum, n_cum)
    acc_cur = _acc(c_cur, n_cur)
    hm = None
    if acc_old is not None and acc_cum is not None and (acc_old + acc_cum) > 0:
        hm = 2 * acc_old * acc_cum / (acc_old + acc_cum)
    conf_n2b = new_as_base / n_cum if n_cum > 0 else None
    conf_b2n = old_as_new / n_old if n_old > 0 else None

    def _fmt(x):
        return '{:.4f}'.format(x) if x is not None else '  -  '

    print('sess {}, acc={} old={} new_cum={} new_cur={} H={} conf(new->base)={} conf(base->new)={}'.format(
        session, _fmt(acc), _fmt(acc_old), _fmt(acc_cum), _fmt(acc_cur), _fmt(hm), _fmt(conf_n2b), _fmt(conf_b2n)))

    return dict(session=session, acc=acc, acc_old=acc_old, acc_new_cum=acc_cum,
                acc_new_cur=acc_cur, hm=hm, conf_new2base=conf_n2b, conf_base2new=conf_b2n)