from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime



def cal_metric(y_true, y_prob, precision_threshold=0.9):
    average_precision = average_precision_score(y_true, y_prob)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    # Find all points where Precision >= threshold
    precision_over_90 = precision >= precision_threshold

    # Among those, find the maximum Recall
    optimal_index = precision_over_90.argmax()

    # Report the optimal Precision and Recall
    optimal_precision = precision[optimal_index]
    optimal_recall = recall[optimal_index]
    try:
        find_threshold = thresholds[optimal_index]
    except Exception as e:
        print(e)
        find_threshold = thresholds[optimal_index-1]


    print(f"AUC: {auc_score:.4f}    AP: {average_precision:.4f}")
    print(f"With threshold {find_threshold:.2f} P-R: {optimal_precision*100:.4f}/{optimal_recall*100:.4f}")
    # # Plot the PR curve
    # plt.figure()
    # plt.step(recall, precision, where='post', label=f'AP={average_precision:.2f}')

    # # Set the figure title and labels
    # plt.xlabel('Recall')
    # plt.ylabel('Precision')
    # plt.title('Precision-Recall Curve')
    # plt.legend(loc='upper right')

    # # Save the figure to a file
    # now = datetime.now()

    # # Format the current time as a string
    # # Adjust the format string as needed
    # time_str = now.strftime("%Y-%m-%d %H:%M:%S")
    # plt.savefig(f'./{time_str}precision_recall_curve.png')

    return {
        'auc': round(auc_score,4),
        'ap': round(average_precision,4),
        '90recall': round(optimal_recall, 4)
    }

def extract_rep_score(model, dataset, batch_size=512, n_worker=16):
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False, num_workers=n_worker, pin_memory = True)
    score_list = []
    label1_list = []
    label2_list = []
    with torch.no_grad():
        for batch_idx, (query, doc, label1, label2) in enumerate(tqdm(train_loader)):
            query = query.cuda()
            doc = doc.cuda()
            try:
                queryfeatures = model.extract_feat(query)
                docfeatures = model.extract_feat(doc)

            except AttributeError:
                # 512
                queryfeatures = model(query)[1]
                docfeatures = model(doc)[1]
                # 128
                # queryfeatures = model(query)[0]
                # docfeatures = model(doc)[0]
            score = F.cosine_similarity(queryfeatures, docfeatures, dim=1)
            score_list.append(score.detach().clone())
            label1_list.extend(list(label1))
            label2_list.extend(list(label2))
        all_score_list_tensor = torch.cat(score_list, dim=0)
    return all_score_list_tensor, label1_list, label2_list

def extract_convnext_score(model, dataset, batch_size=512, n_worker=16):
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False, num_workers=n_worker, pin_memory = True)
    score_list = []
    label1_list = []
    label2_list = []
    with torch.no_grad():
        for batch_idx, (query, doc, label1, label2) in enumerate(tqdm(train_loader)):
            query = query.cuda()
            doc = doc.cuda()

            queryfeatures = model(query)
            docfeatures = model(doc)

            score = F.cosine_similarity(queryfeatures, docfeatures, dim=1)
            score_list.append(score.detach().clone())
            label1_list.extend(list(label1))
            label2_list.extend(list(label2))
        all_score_list_tensor = torch.cat(score_list, dim=0)
    return all_score_list_tensor, label1_list, label2_list

def extract_score_onnx(model, dataset, batch_size=512, n_worker=16):
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False, num_workers=n_worker, pin_memory = True)
    score_list = []
    label1_list = []
    label2_list = []
    input_name = model.get_inputs()[0].name
    output_names = [output.name for output in model.get_outputs()]
    with torch.no_grad():
        for batch_idx, (query, doc, label1, label2) in enumerate(tqdm(train_loader)):
            query_128, query_512 = model.run(output_names, {input_name: query.numpy()})
            doc_128, doc_512 = model.run(output_names, {input_name: doc.numpy()})

            # score = F.cosine_similarity(torch.from_numpy(query_512), torch.from_numpy(doc_512), dim=1)
            score = F.cosine_similarity(torch.from_numpy(query_128), torch.from_numpy(doc_128), dim=1)
            score_list.append(score)
            label1_list.extend(list(label1))
            label2_list.extend(list(label2))
        all_score_list_tensor = torch.cat(score_list, dim=0)
    return all_score_list_tensor, label1_list, label2_list

def extract_score_mm(model, dataset, batch_size=512, n_worker=16):
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False, num_workers=n_worker, pin_memory = True)
    score_list = []
    label1_list = []
    label2_list = []
    with torch.no_grad():
        for batch_idx, (img_1, img_2, query_product_name, recall_product_name, query_first_category_id, recall_first_category_id, label1, label2) in enumerate(tqdm(train_loader)):
            input_data = {
                "image_1": img_1.cuda(),
                "image_2": img_2.cuda(),
                "label": label1.float().cuda(),
                "query_product_name": query_product_name,
                "recall_product_name": recall_product_name,
                "query_first_category_id": query_first_category_id.cuda(),
                "recall_first_category_id": recall_first_category_id.cuda(),
            }
            logits, labels, scores = model(input_data)
            score_list.append(scores.detach().clone())
            label1_list.extend(list(label1))
            label2_list.extend(list(label2))
        all_score_list_tensor = torch.cat(score_list, dim=0)
    return all_score_list_tensor, label1_list, label2_list

def extract_multimodal_score(model, dataset, batch_size=512, n_worker=16):
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False, num_workers=n_worker, pin_memory = True)
    score_list = []
    label_list = []
    with torch.no_grad():
        for batch_idx, (img_1, img_2, query_product_name, recall_product_name, label) in enumerate(tqdm(train_loader)):
            img_1 = img_1.cuda()
            img_2 = img_2.cuda()
            query_feat = model.extract_mm_feat(img_1, query_product_name)
            doc_feat = model.extract_mm_feat(img_2, recall_product_name)
            score = F.cosine_similarity(query_feat, doc_feat, dim=1)
            score_list.append(score.clone())
            label_list.extend(list(label))
        all_score_list_tensor = torch.cat(score_list, dim=0)
    return all_score_list_tensor, label_list


def extract_score_feat(model, dataset, batch_size=512, n_worker=16):
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False, num_workers=n_worker, pin_memory = True)
    score_list = []
    label1_list = []
    label2_list = []
    with torch.no_grad():
        for batch_idx, (feat, label) in enumerate(tqdm(train_loader)):
            input_data = {
                "feat": feat.cuda(),
                "label": label.float().cuda()
            }
            logits, labels, scores = model(input_data)
            score_list.append(scores.detach().clone())
            label1_list.extend(list(label))
            label2_list.extend(list(label))
        all_score_list_tensor = torch.cat(score_list, dim=0)
    return all_score_list_tensor, label1_list, label2_list
