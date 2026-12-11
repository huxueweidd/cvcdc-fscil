from .base import Trainer
import os.path as osp
import json
import torch.nn as nn
from copy import deepcopy

from .helper import *
from utils import *
from dataloader.data_utils import *
from losses import SupContrastive
from augmentations import fantasy


class FSCILTrainer(Trainer):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.set_save_path()
        self.args = set_up_datasets(self.args)
        
        if args.fantasy is not None:
            self.transform, self.num_trans = fantasy.__dict__[args.fantasy]()
        else:
            self.transform = None
            self.num_trans = 0

        self.model = self.model = MYNET(self.args, mode=self.args.base_mode, trans=self.num_trans)
#         self.model = nn.DataParallel(self.model, list(range(self.args.num_gpu)))
        self.model = self.model.cuda()

        if self.args.model_dir is not None:
            print('Loading init parameters from: %s' % self.args.model_dir)
            self.best_model_dict = torch.load(self.args.model_dir)['params']
        else:
            print('random init params')
            if args.start_session > 0:
                print('WARING: Random init weights for new sessions!')
            self.best_model_dict = deepcopy(self.model.state_dict())

    def get_optimizer_base(self):

        optimizer = torch.optim.SGD(self.model.parameters(), self.args.lr_base, momentum=0.9, nesterov=True,
                                    weight_decay=self.args.decay)
        if self.args.schedule == 'Step':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.args.step, gamma=self.args.gamma)
        elif self.args.schedule == 'Milestone':
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=self.args.milestones,
                                                             gamma=self.args.gamma)
        elif self.args.schedule == 'Cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epochs_base)

        return optimizer, scheduler

    def get_dataloader(self, session):
        if session == 0:
            trainset, trainloader, testloader = get_base_dataloader(self.args)
        else:
            trainset, trainloader, testloader = get_new_dataloader(self.args, session)
        return trainset, trainloader, testloader
        
    def train(self):
        args = self.args
        t_start_time = time.time()

        # init train statistics
        result_list = [args]

        for session in range(args.start_session, args.sessions):

            train_set, trainloader, testloader = self.get_dataloader(session)

            self.model.load_state_dict(self.best_model_dict)

            if session == 0:  # load base class train img label
                
                train_set.multi_train = True
                print('new classes for this session:\n', np.unique(train_set.targets))
                optimizer, scheduler = self.get_optimizer_base()
                criterion = SupContrastive()
                criterion = criterion.cuda()
                
                for epoch in range(args.epochs_base):
                    start_time = time.time()
                    # train base sess
                    tl, tl_joint, tl_moco, tl_moco_global, tl_moco_small, ta = base_train(self.model, trainloader, criterion, optimizer, scheduler, epoch, self.transform, args)
                    # test model with all seen class
                    tsl, tsa = test(self.model, testloader, epoch, self.transform, args, session)

                    # save better model
                    if (tsa * 100) >= self.trlog['max_acc'][session]:
                        self.trlog['max_acc'][session] = float('%.3f' % (tsa * 100))
                        self.trlog['max_acc_epoch'] = epoch
                        save_model_dir = os.path.join(args.save_path, 'session' + str(session) + '_max_acc.pth')
                        torch.save(dict(params=self.model.state_dict()), save_model_dir)
                        torch.save(optimizer.state_dict(), os.path.join(args.save_path, 'optimizer_best.pth'))
                        self.best_model_dict = deepcopy(self.model.state_dict())
                        print('********A better model is found!!**********')
                        print('Saving model to :%s' % save_model_dir)
                    print('best epoch {}, best test acc={:.3f}'.format(self.trlog['max_acc_epoch'],
                                                                       self.trlog['max_acc'][session]))

                    self.trlog['train_loss'].append(tl)
                    self.trlog['train_acc'].append(ta)
                    self.trlog['test_loss'].append(tsl)
                    self.trlog['test_acc'].append(tsa)
                    lrc = scheduler.get_last_lr()[0]
                    result_list.append(
'epoch:%03d,lr:%.4f,training_loss:%.5f,joint_loss:%.5f, moco_loss:%.5f, moco_loss_global:%.5f, moco_loss_small:%.5f,training_acc:%.5f,test_loss:%.5f,test_acc:%.5f'% (epoch, lrc, tl, tl_joint, tl_moco, tl_moco_global, tl_moco_small, ta, tsl, tsa))    
                    print('This epoch takes %d seconds' % (time.time() - start_time),
                          '\nstill need around %.2f mins to finish this session' % (
                                  (time.time() - start_time) * (args.epochs_base - epoch) / 60))
                    scheduler.step()

                result_list.append('Session {}, Test Best Epoch {},\nbest test Acc {:.4f}\n'.format(
                    session, self.trlog['max_acc_epoch'], self.trlog['max_acc'][session], ))

                if not args.not_data_init:
                    self.model.load_state_dict(self.best_model_dict)
                    train_set.multi_train = False
                    self.model = replace_base_fc(train_set, testloader.dataset.transform, self.transform, self.model, args)
                    best_model_dir = os.path.join(args.save_path, 'session' + str(session) + '_max_acc.pth')
                    print('Replace the fc with average embedding, and save it to :%s' % best_model_dir)
                    self.model.mode = 'avg_cos'
                    tsl, tsa = test(self.model, testloader, 0, self.transform, args, session)
                    self.best_model_dict = deepcopy(self.model.state_dict())
                    torch.save(dict(params=self.model.state_dict()), best_model_dir)
                    if (tsa * 100) >= self.trlog['max_acc'][session]:
                        self.trlog['max_acc'][session] = float('%.3f' % (tsa * 100))
                        print('The new best test acc of base session={:.3f}'.format(self.trlog['max_acc'][session]))
                        

            else:  # incremental learning sessions
                print("training session: [%d]" % session)

                self.model.mode = self.args.new_mode
                self.model.eval()
                train_transform = trainloader.dataset.transform
                trainloader.dataset.transform = testloader.dataset.transform
                self.model.update_fc(trainloader, np.unique(train_set.targets), self.transform, session)
                if args.use_soft:
                    self.model.soft_calibration(args, session, self.num_trans)
                if args.incft:
                    trainloader.dataset.transform = train_transform
                    train_set.multi_train = True
                    update_fc_ft(trainloader, self.transform, self.model, self.num_trans, session, args) 

                tsl, tsa = test(self.model, testloader, 0, self.transform, args, session)

                # save model
                self.trlog['max_acc'][session] = float('%.3f' % (tsa * 100))
                save_model_dir = os.path.join(args.save_path, 'session' + str(session) + '_max_acc.pth')
                torch.save(dict(params=self.model.state_dict()), save_model_dir)
                self.best_model_dict = deepcopy(self.model.state_dict())
                print('Saving model to :%s' % save_model_dir)
                print('  test acc={:.3f}'.format(self.trlog['max_acc'][session]))

                result_list.append('Session {}, test Acc {:.3f}\n'.format(session, self.trlog['max_acc'][session]))

        result_list.append('Base Session Best Epoch {}\n'.format(self.trlog['max_acc_epoch']))
        result_list.append(self.trlog['max_acc'])
        print(self.trlog['max_acc'])
        save_list_to_txt(os.path.join(args.save_path, 'results.txt'), result_list)

        t_end_time = time.time()
        total_time = (t_end_time - t_start_time) / 60
        print('Base Session Best epoch:', self.trlog['max_acc_epoch'])
        print('Total time used %.2f mins' % total_time)
        
    def set_save_path(self):
        mode = self.args.base_mode + '-' + self.args.new_mode
        if not self.args.not_data_init:
            mode = mode + '-' + 'data_init'

        self.args.save_path = '%s/' % self.args.dataset
        self.args.save_path = self.args.save_path + '%s/' % self.args.project

        self.args.save_path = self.args.save_path + '%s-start_%d/' % (mode, self.args.start_session)
        if self.args.schedule == 'Milestone':
            mile_stone = str(self.args.milestones).replace(" ", "").replace(',', '_')[1:-1]
            self.args.save_path = self.args.save_path + 'Epo_%d-Lr_%.4f-MS_%s-Gam_%.2f-Bs_%d-Mom_%.2f' % (
                self.args.epochs_base, self.args.lr_base, mile_stone, self.args.gamma, self.args.batch_size_base,
                self.args.momentum)
        elif self.args.schedule == 'Step':
            self.args.save_path = self.args.save_path + 'Epo_%d-Lr_%.4f-Step_%d-Gam_%.2f-Bs_%d-Mom_%.2f' % (
                self.args.epochs_base, self.args.lr_base, self.args.step, self.args.gamma, self.args.batch_size_base,
                self.args.momentum)
        elif self.args.schedule == 'Cosine':
            self.args.save_path = self.args.save_path + 'Cosine-Epo_%d-Lr_%.4f' % (
                self.args.epochs_base, self.args.lr_base)
            
        if 'cos' in mode:
            self.args.save_path = self.args.save_path + '-T_%.2f' % (self.args.temperature)

        if 'ft' in self.args.new_mode:
            self.args.save_path = self.args.save_path + '-ftLR_%.3f-ftEpoch_%d' % (
                self.args.lr_new, self.args.epochs_new)
        self.args.save_path = self.args.save_path + f'-fantasy_{self.args.fantasy}'
        self.args.save_path = self.args.save_path + '-alpha_%.2f-beta_%.2f' % (self.args.alpha, self.args.beta)
        if self.args.debug:
            self.args.save_path = os.path.join('debug', self.args.save_path)

        # Optional experiment tag: keeps independent runs of the same configuration
        # in separate directories instead of overwriting each other.
        _tag = os.environ.get('SAVC_RUN_TAG')
        if _tag:
            self.args.save_path = self.args.save_path.rstrip('/') + '-' + _tag

        self.args.save_path = os.path.join('checkpoint', self.args.save_path)
        ensure_path(self.args.save_path)
        return None
    def train_test(self):
        args = self.args
        accury_list = []
        for session in range(args.start_session, args.sessions):
            train_set, trainloader, testloader = self.get_dataloader(session)
            model_path = 'test/{0}/session{1}_max_acc.pth'.format("test", session)
            best_model_dict = torch.load(model_path)['params']
            self.model.load_state_dict(best_model_dict)
            print('new classes for this session:\n', np.unique(train_set.targets))
            tsl, tsa = test(self.model, testloader, 0, self.transform, args, session)
            tsa = round(tsa, 4) * 100
            accury_list.append(tsa)
        print(accury_list)


class FSCILTester(Trainer):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.args = set_up_datasets(self.args)
        if args.fantasy is not None:
            self.transform, self.num_trans = fantasy.__dict__[args.fantasy]()
        else:
            self.transform = None
            self.num_trans = 0
        
        self.model = self.model = MYNET(self.args, mode=self.args.base_mode, trans=self.num_trans)
#         self.model = nn.DataParallel(self.model, list(range(self.args.num_gpu)))
        self.model = self.model.cuda()    
        if args.fantasy is not None:
            self.transform, self.num_trans = fantasy.__dict__[args.fantasy]()
        else:
            self.transform = None
            self.num_trans = 0   
    
    def train(self):
        pass
    def get_dataloader(self, session):
        if session == 0:
            trainset, trainloader, testloader = get_base_dataloader(self.args)
        else:
            trainset, trainloader, testloader = get_new_dataloader(self.args, session)
        return trainset, trainloader, testloader

    def test(self):
        # Baseline
        # HFF
        # CVC
        # Soft
        # HFF&CVC
        args = self.args
        dataset_name = args.dataset
        method = args.method
        accury_list = []
        if dataset_name == 'cifar100':
            start_session = 0
            sessions = 9
        elif dataset_name == 'cub200':
            start_session = 0
            sessions = 11
        elif dataset_name == 'mini_imagenet':
            start_session = 0
            sessions = 9
        metrics_list = []
        for session in range(start_session, sessions):
            _, _, testloader = self.get_dataloader(session)
            model_path = 'save_checkpoints/{0}/{1}/session{2}_max_acc.pth'.format(method, dataset_name,session)
            print("model path: ", model_path)
            best_model_dict = torch.load(model_path)['params']
            self.model.load_state_dict(best_model_dict)
            # print('new classes for this session:\n', np.unique(train_set.targets))
            metrics = test_detail(self.model, testloader, self.transform, args, session)
            metrics_list.append(metrics)
            accury_list.append(round(metrics['acc'] * 100, 2))
        print(accury_list)
        # =============== 新增代码 ===============
        if len(accury_list) > 0:
            last_acc = accury_list[-1]
            avg_acc = sum(accury_list) / len(accury_list)
            avg_acc = round(avg_acc, 2) # 保留两位小数
            
            print(f"Last Acc: {last_acc}%")
            print(f"Average Acc: {avg_acc}%")
        else:
            print("Error: The accuracy list is empty.")

        # =============== old/new 详细指标导出 ===============
        out_dir = 'experiments_data/old_new_breakdown/{}'.format(dataset_name)
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        out_path = '{}/old_new_metrics_{}.json'.format(out_dir, method)
        with open(out_path, 'w') as f:
            json.dump(metrics_list, f, indent=2)
        print('Detailed old/new metrics saved to:', out_path)
