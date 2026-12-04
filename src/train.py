
import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
choose_k=2
threshold=0.95
from networks_open_world import RelationClassification, LabelGeneration
from dref import DREF
from relation import (RASA, create_reference_model,
                                   build_known_subspace_from_loader,
                                   compute_known_energy_ratio,
                                   compute_reference_energy_mu)
from transformers import AdamW
from transformers import BertTokenizer
import torch
from torch import nn
import torch.nn.functional as F
import random
import numpy as np
import time, json
import datetime
from transformers import get_linear_schedule_with_warmup
from torch.utils.data import TensorDataset, random_split, Subset
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from sklearn.metrics import f1_score
from collections import Counter
from itertools import cycle
from utils import entropy, MarginLoss, cluster_acc, accuracy, AverageMeter, ClusterEvaluation
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, homogeneity_score, completeness_score, v_measure_score
import pickle


# ------------------------functions----------------------------

def flat_accuracy(preds, labels):
    pred_flat = np.argmax(preds, axis=1).flatten()
    labels_flat = labels.flatten()
    non_zero_idx = (labels_flat != 0)
    if np.sum(non_zero_idx) == 0:
        return 0.0
    return np.sum(pred_flat[non_zero_idx] == labels_flat[non_zero_idx]) / len(labels_flat[non_zero_idx])


def format_time(elapsed):
    elapsed_rounded = int(round((elapsed)))
    return str(datetime.timedelta(seconds=elapsed_rounded))

# cited: https://github.com/INK-USC/DualRE/blob/master/utils/scorer.py#L26
def score(key, prediction, label_map=None, label_num=-1, verbose=True, NO_RELATION=0):
    correct_by_relation = Counter()
    guessed_by_relation = Counter()
    gold_by_relation = Counter()

    if not label_map:
        for row in range(len(key)):
            gold = key[row]
            guess = prediction[row]

            if gold == NO_RELATION and guess == NO_RELATION:
                pass
            elif gold == NO_RELATION and guess != NO_RELATION:
                guessed_by_relation[guess] += 1
            elif gold != NO_RELATION and guess == NO_RELATION:
                gold_by_relation[gold] += 1
            elif gold != NO_RELATION and guess != NO_RELATION:
                guessed_by_relation[guess] += 1
                gold_by_relation[gold] += 1
                if gold == guess:
                    correct_by_relation[guess] += 1
    else:
        for row in range(len(key)):
            gold = key[row]
            guess = prediction[row]
            if guess >= label_num:
                guess = label_map[guess]
            if gold == NO_RELATION and guess == NO_RELATION:
                pass
            elif gold == NO_RELATION and guess != NO_RELATION:
                guessed_by_relation[guess] += 1
            elif gold != NO_RELATION and guess == NO_RELATION:
                gold_by_relation[gold] += 1
            elif gold != NO_RELATION and guess != NO_RELATION:
                guessed_by_relation[guess] += 1
                gold_by_relation[gold] += 1
                if gold == guess:
                    correct_by_relation[guess] += 1

    prec_micro = 1.0
    if sum(guessed_by_relation.values()) > 0:
        prec_micro = float(sum(correct_by_relation.values())) / float(sum(guessed_by_relation.values()))
    recall_micro = 0.0
    if sum(gold_by_relation.values()) > 0:
        recall_micro = float(sum(correct_by_relation.values())) / float(sum(gold_by_relation.values()))
    f1_micro = 0.0
    if prec_micro + recall_micro > 0.0:
        f1_micro = 2.0 * prec_micro * recall_micro / (prec_micro + recall_micro)

    return prec_micro, recall_micro, f1_micro


def define_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def compute_kld(p_logit, q_logit):
    return torch.sum(p_logit * (torch.log(p_logit + 1e-16) - torch.log(q_logit + 1e-16)), dim=-1)


def train(model, device, train_label_loader, train_unlabel_loader, optimizer, epoch,
          num_seen, relation, known_subspace, mu_labeled_ema, rsa_weight):
    model.train()
    bce = nn.BCELoss(reduction='none')
    unlabel_loader_iter = cycle(train_unlabel_loader)
    total_train_loss = AverageMeter('total_loss', ':.4e')
    total_entropy_loss = AverageMeter('entropy_loss', ':.4e')
    total_ce_loss = AverageMeter('ce_loss', ':.4e')
    total_bce_loss = AverageMeter('bce_loss', ':.4e')
    total_fixmatch_loss = AverageMeter('fixmatch_loss', ':.4e')

    cosine = nn.CosineSimilarity(dim=-1)

    for step, batch_label in enumerate(train_label_loader):
        batch_unlabel = next(unlabel_loader_iter)

        b_input_ids_label = batch_label[0].to(device)
        b_input_mask_label = batch_label[1].to(device)
        b_labels_label = batch_label[2].to(device)
        b_e1_pos_label = batch_label[3].to(device)
        b_e2_pos_label = batch_label[4].to(device)

        b_input_ids_unlabel = batch_unlabel[0].to(device)
        b_input_mask_unlabel = batch_unlabel[1].to(device)
        b_labels_unlabel = batch_unlabel[2].to(device)
        b_e1_pos_unlabel = batch_unlabel[3].to(device)
        b_e2_pos_unlabel = batch_unlabel[4].to(device)


        all_in = torch.cat([b_input_ids_label, b_input_ids_unlabel], dim=0)
        all_am = torch.cat([b_input_mask_label, b_input_mask_unlabel], dim=0)
        all_e1 = torch.cat([b_e1_pos_label, b_e1_pos_unlabel], dim=0)
        all_e2 = torch.cat([b_e2_pos_label, b_e2_pos_unlabel], dim=0)

        lab_mask = torch.cat([torch.ones(len(b_labels_label), device=device),
                                torch.zeros(len(b_labels_unlabel), device=device)]).bool()

        optimizer.zero_grad()

        logits_label, feat_label, mem_logits_l, _ = model(
            input_ids=b_input_ids_label, attention_mask=b_input_mask_label,
            e1_pos=b_e1_pos_label, e2_pos=b_e2_pos_label)
        logits_unlabel, feat_unlabel, _, _ = model(
            input_ids=b_input_ids_unlabel, attention_mask=b_input_mask_unlabel,
            e1_pos=b_e1_pos_unlabel, e2_pos=b_e2_pos_unlabel)
        mem_loss = F.cross_entropy(mem_logits_l, b_labels_label)
        
        logits_label_dual, feat_label_dual, _, _ = model(
            input_ids=b_input_ids_label, attention_mask=b_input_mask_label,
            e1_pos=b_e1_pos_label, e2_pos=b_e2_pos_label)
        logits_unlabel_dual, feat_unlabel_dual, _, _ = model(
            input_ids=b_input_ids_unlabel, attention_mask=b_input_mask_unlabel,
            e1_pos=b_e1_pos_unlabel, e2_pos=b_e2_pos_unlabel)

        feat_all = torch.cat([feat_label, feat_unlabel], dim=0)
        feat_dual = torch.cat([feat_label_dual, feat_unlabel_dual], dim=0)
        cos_sim = cosine(feat_all.unsqueeze(1), feat_dual.unsqueeze(0)) / 0.05
        con_labels = torch.arange(cos_sim.size(0)).long().to(device)

        cl_loss = F.cross_entropy(cos_sim, con_labels)

        prob_label = F.softmax(logits_label, dim=1)
        prob_unlabel = F.softmax(logits_unlabel, dim=1)

        
        pseudo_label = prob_unlabel.detach()
        max_probs, targets_u = torch.max(pseudo_label, dim=-1)

        index_id = targets_u.lt(num_seen).float()
        index_ood = targets_u.ge(num_seen).float()

        mask_id = (index_id * max_probs).ge(threshold).float()
        mask_id_weight = torch.where(mask_id == 1.0, max_probs, mask_id)
        mask = mask_id_weight

        
        feat = torch.cat([feat_label, feat_unlabel], dim=0)
        feat_detach = feat.detach()
        feat_norm = feat_detach / torch.norm(feat_detach, 2, 1, keepdim=True)
        cosine_dist = torch.mm(feat_norm, feat_norm.t())

        labeled_len = len(b_labels_label)

        if labeled_len < choose_k:
            continue

        pos_pairs = []
        target_np = b_labels_label.cpu().numpy()

        for i in range(labeled_len):
            target_i = target_np[i]
            idxs = np.where(target_np == target_i)[0]
            if len(idxs) == 1:
                pos_pairs.append(idxs[0])
            else:
                selec_idx = np.random.choice(idxs, 1)
                while selec_idx == i:
                    selec_idx = np.random.choice(idxs, 1)
                pos_pairs.append(int(selec_idx))

        unlabel_cosine_dist = cosine_dist[labeled_len:, :]
        vals, pos_idx = torch.topk(unlabel_cosine_dist, 2, dim=1)

        max_pos = torch.topk(cosine_dist[:labeled_len, pos_idx[:, 1]], choose_k, dim=0)[0][choose_k - 1]
        mask_1 = (vals[:, 1] - max_pos).ge(0).float()
        mask_0 = (vals[:, 1] - max_pos).lt(0).float()

        pos_idx_1 = (pos_idx[:, 1] * mask_1).cpu().numpy()
        pos_idx_0 = (pos_idx[:, 0] * mask_0).cpu().numpy()
        pos_idx = (pos_idx_1 + pos_idx_0).flatten().astype(int).tolist()

        pos_pairs.extend(pos_idx)

        prob = torch.cat([prob_label, prob_unlabel], dim=0)
        batch_all = prob.shape[0]
        pos_prob = prob[pos_pairs, :]
        pos_sim = torch.bmm(prob.view(batch_all, 1, -1), pos_prob.view(batch_all, -1, 1)).squeeze()
        ones = torch.ones_like(pos_sim)

        row = list(range(len(pos_pairs)))
        weight = cosine_dist[row, pos_pairs]

        if torch.sum(mask) > 0:
            fixmatch_loss = (F.cross_entropy(logits_unlabel, targets_u, reduction='none') * mask).mean()
        else:
            fixmatch_loss = (F.cross_entropy(logits_unlabel, targets_u, reduction='none') * mask).mean()

        bce_loss = (bce(pos_sim, ones) * weight).mean()
        entropy_loss = entropy(torch.mean(prob, 0))
        ce_loss = (F.cross_entropy(logits_label, b_labels_label, reduction='none')).mean()

        loss = -entropy_loss + ce_loss + bce_loss + fixmatch_loss + cl_loss * 0.4
        loss = loss + mem_loss * rsa_weight

        with torch.no_grad():
            all_f = torch.cat([feat_label, feat_unlabel], dim=0)
            er = compute_known_energy_ratio(all_f, known_subspace)
            eep_mask = torch.cat([torch.ones(len(b_labels_label), device=device),
                                    torch.zeros(len(b_labels_unlabel), device=device)]).bool()
            ref_mu = mu_labeled_ema if mu_labeled_ema is not None else 0.5
            ratio = (1.0 - er / (ref_mu + 1e-6)).clamp(0.0, 1.0)
            aw =  ratio * (~eep_mask).float()
            relation.set_projection_weight(aw)

        total_train_loss.update(loss.detach().item())
        total_fixmatch_loss.update(fixmatch_loss.detach().item())
        total_bce_loss.update(bce_loss.detach().item())
        total_ce_loss.update(ce_loss.detach().item())
        total_entropy_loss.update(entropy_loss.detach().item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        torch.cuda.empty_cache()

    print("epoch:{}\taverage_total_loss:{:.4f}\taverage_bce_loss:{:.4f}\taverage_ce_loss:{:.4f}\taverage_entropy_loss:{:.4f}\taverage_fixmatch_loss:{:.4f}".format(
        epoch, total_train_loss.avg, total_bce_loss.avg, total_ce_loss.avg, total_entropy_loss.avg, total_fixmatch_loss.avg))

    return 0


def cluster_eval(unseen_label_ids, predict_labels):
    cluster_eval_result = ClusterEvaluation(unseen_label_ids, predict_labels).printEvaluation()
    print('B3', cluster_eval_result)
    nmi = normalized_mutual_info_score(unseen_label_ids, predict_labels)
    print('NMI', nmi)
    print('ARI', adjusted_rand_score(unseen_label_ids, predict_labels))
    print('Homogeneity', homogeneity_score(unseen_label_ids, predict_labels))
    print('Completeness', completeness_score(unseen_label_ids, predict_labels))
    print('V_measure', v_measure_score(unseen_label_ids, predict_labels))
    return {'B3': cluster_eval_result, 'NMI': nmi}


def val(model, labeled_num, device, dev_loader, epoch):
    model.eval()
    preds = np.array([])
    targets = np.array([])
    confs = np.array([])
    embeddings = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(dev_loader):
            b_input_ids = batch[0].to(device)
            b_input_mask = batch[1].to(device)
            b_labels = batch[2].to(device)
            b_e1_pos = batch[3].to(device)
            b_e2_pos = batch[4].to(device)

            result = model(b_input_ids, token_type_ids=None,
                                  attention_mask=b_input_mask,
                                  e1_pos=b_e1_pos, e2_pos=b_e2_pos)
            output, feat = result[0], result[1]
            prob = F.softmax(output, dim=1)
            conf, pred = prob.max(1)
            embeddings.append(feat.cpu().numpy())
            targets = np.append(targets, b_labels.cpu().numpy())
            preds = np.append(preds, pred.cpu().numpy())
            confs = np.append(confs, conf.cpu().numpy())

    targets = targets.astype(int)
    preds = preds.astype(int)

    seen_mask = targets < labeled_num
    unseen_mask = ~seen_mask
    overall_acc, label_map = cluster_acc(preds, targets, labeled_num)
    seen_acc = accuracy(preds[seen_mask], targets[seen_mask])
    unseen_acc, unlabel_map = cluster_acc(preds[unseen_mask], targets[unseen_mask], labeled_num)

    print("-" * 10 + "epoch:{}".format(epoch) + "-" * 10)
    print('Test overall acc {:.4f}, seen acc {:.4f}, unseen acc {:.4f}'.format(overall_acc, seen_acc, unseen_acc))
    print("SET NO_RELATION ID: 0")

    prec_micro, recall_micro, f1_micro = score(targets[seen_mask], preds[seen_mask])
    print("seen_label Precision (micro): {:.3%}".format(prec_micro))
    print("seen_lable   Recall (micro): {:.3%}".format(recall_micro))
    print("seen_label       F1 (micro): {:.3%}".format(f1_micro))

    prec_micro, recall_micro, f1_micro = score(targets[unseen_mask], preds[unseen_mask], unlabel_map, labeled_num)
    print("unseen_label Precision (micro): {:.3%}".format(prec_micro))
    print("unseen_lable   Recall (micro): {:.3%}".format(recall_micro))
    print("unseen_label       F1 (micro): {:.3%}".format(f1_micro))

    prec_micro, recall_micro, f1_micro = score(targets, preds, label_map, labeled_num)
    print("total_label Precision (micro): {:.3%}".format(prec_micro))
    print("total_lable   Recall (micro): {:.3%}".format(recall_micro))
    print("total_label       F1 (micro): {:.3%}".format(f1_micro))
    print("-" * 20)

    result_clu = cluster_eval(targets, preds)
    result = {"overall_acc": overall_acc}
    for key, val in result_clu.items():
        result[key] = val

    return overall_acc, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='SemEval',
                        choices=['SemEval', 'Wiki80', 'KBP37'],
                        help='Dataset to use')
    parser.add_argument('--label_ratio', type=float, default=0.05,
                        help='Ratio of seen class samples used as labeled data (0.05, 0.1, 0.3, 0.5)')
    parser.add_argument('--label_of_train', type=float, default=0.5,
                        help='Ratio of relation types used as seen classes')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Total batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--pretrain_ckpt', type=str, default='bert-base-uncased',
                        help='Path to pretrained BERT model')
    parser.add_argument('--cuda_device', type=str, default='0',
                        help='CUDA device')
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='Override cache directory path')
    parser.add_argument('--saa_weight', type=float, default=0.5)
    parser.add_argument('--aperture', type=float, default=4.0)
    parser.add_argument('--rsa_weight', type=float, default=0.15)
    parser.add_argument('--smoke_test', action='store_true',
                        help='Run smoke test with reduced epochs')

    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 2
        print("SMOKE TEST MODE: running {} epochs".format(args.epochs))

    define_random_seed(args.seed)

    DATASET = args.dataset
    DATASET_LABELS = {
        'SemEval': 19,
        'Wiki80': 80,
        'KBP37': 37,
    }
    NUM_LABELS = DATASET_LABELS[DATASET]
    LABEL_OF_TRAIN = args.label_of_train
    LABEL_RATIO = args.label_ratio
    LABEL_BATCH_SIZE = int(args.batch_size * 0.25)  # labeled:unlabeled = 1:3
    MAX_LENGTH = 128
    EPOCHS = args.epochs
    LR = args.lr
    EPS = 1e-8

    print(f"Dataset: {DATASET}, NUM_LABELS: {NUM_LABELS}")
    print(f"Label ratio: {LABEL_RATIO}, Label of train: {LABEL_OF_TRAIN}")
    print(f"Batch size: {args.batch_size}, Label batch: {LABEL_BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}, LR: {LR}")

    # Setup CUDA
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data paths
    dataset_lower = DATASET.lower()
    cash_dir = getattr(args, 'cache_dir', None) or f"data/cash_{dataset_lower}"
    ratio_dir = f"{dataset_lower}_{LABEL_RATIO}"
    cash_file = os.path.join(cash_dir, ratio_dir)

    if not os.path.exists(cash_file):
        print(f"ERROR: Cached dataset not found: {cash_file}")
        print("Please run preprocess_data.py first to generate cached datasets.")
        sys.exit(1)

    # Load datasets
    label_id = json.load(open(f'data/{DATASET}/relation2id.json', 'r'))
    label_num = int(len(label_id.values()) * LABEL_OF_TRAIN)
    print(f"Total relations: {len(label_id)}, Seen classes: {label_num}")

    # Load cached datasets
    with open(os.path.join(cash_file, "labeled_dataset.pth"), "rb") as f:
        labeled_dataset = pickle.load(f)
    with open(os.path.join(cash_file, "unlabeled_dataset.pth"), "rb") as f:
        unlabeled_dataset_total = pickle.load(f)

    print(f"Labeled samples: {len(labeled_dataset)}, Unlabeled samples: {len(unlabeled_dataset_total)}")

    labeled_dataloader = DataLoader(
        labeled_dataset,
        sampler=RandomSampler(labeled_dataset),
        batch_size=LABEL_BATCH_SIZE,
        drop_last=True
    )

    unlabeled_dataloader = DataLoader(
        unlabeled_dataset_total,
        sampler=RandomSampler(unlabeled_dataset_total),
        batch_size=args.batch_size - LABEL_BATCH_SIZE
    )

    # Validation dataset
    cached_val_dataset_file = os.path.join(cash_dir, "val_dataset.pth")
    if not os.path.exists(cached_val_dataset_file):
        print("Validation dataset not found!")
        sys.exit(1)
    with open(cached_val_dataset_file, "rb") as f:
        val_dataset = pickle.load(f)
    validation_dataloader = DataLoader(
        val_dataset,
        sampler=SequentialSampler(val_dataset),
        batch_size=args.batch_size
    )

    # Test dataset
    cached_test_dataset_file = os.path.join(cash_dir, "test_dataset.pth")
    if not os.path.exists(cached_test_dataset_file):
        print("Test dataset not found!")
        sys.exit(1)
    with open(cached_test_dataset_file, "rb") as f:
        test_dataset = pickle.load(f)
    test_dataloader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=args.batch_size
    )

    # Load BERT model
    pretrain_ckpt = args.pretrain_ckpt
    if not os.path.isabs(pretrain_ckpt) and not os.path.exists(pretrain_ckpt):
        # Try local path
        if os.path.exists('bert-base-uncased'):
            pretrain_ckpt = 'bert-base-uncased'

    print(f"Loading model from: {pretrain_ckpt}")

    modelf1 = DREF(pretrain_ckpt, num_total=int(NUM_LABELS), num_seen=label_num)
    modelf1.to(device)

    relation, ref_m, sa, mu_ema = None, None, None, None

    target = modelf1.base
    ref_m = create_reference_model(target)
    ref_m.to(device)
    relation = RASA(target, saa_weight=args.saa_weight)
    sa = build_known_subspace_from_loader(target, labeled_dataloader, device, aperture=args.aperture)
    if sa is not None:
        relation.set_conceptor(sa)
        mu_ema = compute_reference_energy_mu(ref_m, labeled_dataloader, sa, device)
        print(f"  subspace={sa.shape} mu={mu_ema:.4f}")

    optimizer1 = AdamW(modelf1.parameters(), lr=LR, eps=EPS)

    print("Training start...")
    total_t0 = time.time()
    best_performance = 0
    best_model_path = f"./best_model_{dataset_lower}_{LABEL_RATIO}/"
    os.makedirs(best_model_path, exist_ok=True)

    for epoch in range(EPOCHS):
        train(modelf1, device, labeled_dataloader, unlabeled_dataloader, optimizer1,
              epoch=epoch, num_seen=label_num,
              relation=relation, ref_model=ref_m, known_subspace=sa,
             mu_labeled_ema=mu_ema,rsa_weight=args.rsa_weight)

        overall_acc, _ = val(modelf1, label_num, device, validation_dataloader, epoch)

        if overall_acc > best_performance:
            best_performance = overall_acc
            torch.save(modelf1.state_dict(),
                       os.path.join(best_model_path, "best_model.pt"))
            print(f"Best model saved with val_acc: {best_performance:.4f}")

    # Load best model and evaluate on test set
    best_model_file = os.path.join(best_model_path, "best_model.pt")
    if os.path.exists(best_model_file):
        modelf1.load_state_dict(torch.load(best_model_file))
        print("Loaded best model for test evaluation")

    _, result = val(modelf1, label_num, device, test_dataloader, -1)
    print(f"\nFinal test result: {json.dumps(result, indent=2)}")

    # Save result to a uniquely-named JSON file
    result_file = f"result_{DATASET}_{LABEL_OF_TRAIN}_{LABEL_RATIO}_seed{args.seed}.json"
    full_result = {
        "dataset": DATASET,
        "label_ratio": LABEL_RATIO,
        "label_of_train": LABEL_OF_TRAIN,
        "num_labels": NUM_LABELS,
        "num_seen": label_num,
        "epochs": EPOCHS,
        "best_val_acc": best_performance,
        "test_result": result,
    }
    with open(result_file, 'w') as f:
        json.dump(full_result, f, indent=2)
    print(f"Result saved to {result_file}")

    # Also append to a running summary CSV
    summary_file = "all_results.csv"
    file_exists = os.path.exists(summary_file)
    with open(summary_file, 'a') as f:
        if not file_exists:
            f.write("dataset,label_of_train,label_ratio,overall_acc,seen_acc,unseen_acc,best_val_acc\n")
        # seen/unseen not in result dict by default; we add them from val's print
        f.write(f"{DATASET},{LABEL_OF_TRAIN},{LABEL_RATIO},{result['overall_acc']:.4f},, ,{best_performance:.4f}\n")

    print("Training complete!")
    print("Total training took {:} (h:mm:ss)".format(format_time(time.time() - total_t0)))

    # Clear CUDA cache to avoid fragmentation between experiments
    torch.cuda.empty_cache()
    del modelf1
    del optimizer1

    return result


if __name__ == "__main__":
    main()
