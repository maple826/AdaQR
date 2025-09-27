import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from FlagEmbedding import FlagModel
from sklearn.model_selection import train_test_split
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import itertools
import torch
import json
import numpy as np
import pytrec_eval
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from scipy.stats import mode

from sklearn.metrics.pairwise import cosine_similarity

torch.manual_seed(42
)

# Dense Reasoner Model
class Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_num):
        super().__init__()
        self.net = nn.Sequential()
        
        if layer_num == 1:
            self.net.append(nn.Linear(input_dim, hidden_dim))
            self.net.append(nn.Tanh())
        else:
            self.net.append(nn.Linear(input_dim, hidden_dim))
            self.net.append(nn.Tanh())
            
            for _ in range(layer_num - 1):
                self.net.append(nn.Linear(hidden_dim, hidden_dim))
                self.net.append(nn.Tanh())
        
        self.net.append(nn.Linear(hidden_dim, input_dim))

    def forward(self, x):
        return self.net(x)

# Reasoner Router Model
class CenterThresholdClassifier:
    def __init__(self, metric="cosine", threshold=None, ratio=None):
        self.metric = metric
        self.threshold = threshold
        self.ratio = ratio
        self.center = None

    def fit(self, no_benign_embs):
        self.center = np.mean(no_benign_embs, axis=0)

        if self.ratio is not None:
            scores = self._compute_score(no_benign_embs)
            perc = 100 * (1 - self.ratio)  
            self.threshold = np.percentile(scores, perc)

    def _compute_score(self, X):
        if self.metric == "cosine":
            sims = cosine_similarity(X, self.center.reshape(1, -1)).ravel()
            return sims  
        elif self.metric == "euclidean":
            dists = np.linalg.norm(X - self.center, axis=1)
            return -dists
        else:
            raise ValueError("Not supported metric: {}".format(self.metric))

    def predict_proba(self, X):
        return self._compute_score(X)

    def predict(self, X):
        scores = self._compute_score(X)
        return (scores >= self.threshold).astype(int)

def calculate_retrieval_metrics(results, qrels, k_values=[10]):
    # https://github.com/beir-cellar/beir/blob/f062f038c4bfd19a8ca942a9910b1e0d218759d4/beir/retrieval/evaluation.py#L66
    # follow evaluation from BEIR, which is just using the trec eval
    ndcg = {}
    _map = {}
    recall = {}
    precision = {}
    mrr = {"MRR": 0}

    for k in k_values:
        ndcg[f"NDCG@{k}"] = 0.0
        _map[f"MAP@{k}"] = 0.0
        recall[f"Recall@{k}"] = 0.0
        precision[f"P@{k}"] = 0.0

    map_string = "map_cut." + ",".join([str(k) for k in k_values])
    ndcg_string = "ndcg_cut." + ",".join([str(k) for k in k_values])
    recall_string = "recall." + ",".join([str(k) for k in k_values])
    precision_string = "P." + ",".join([str(k) for k in k_values])

    # https://github.com/cvangysel/pytrec_eval/blob/master/examples/simple_cut.py
    # qrels = {qid: {'pid': [0/1] (relevance label)}}
    # results = {qid: {'pid': float (retriever score)}}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels,
                                               {ndcg_string, "recip_rank"})
    scores = evaluator.evaluate(results)

    for query_id in scores.keys():
        for k in k_values:
            ndcg[f"NDCG@{k}"] += scores[query_id]["ndcg_cut_" + str(k)]

    return scores

    for k in k_values:
        ndcg[f"NDCG@{k}"] = round(ndcg[f"NDCG@{k}"] / len(scores), 5)

    output = {**ndcg, **_map, **recall, **precision, **mrr}
    return output


def get_embedding_model(embedding_model):
    if embedding_model in ['bge-m3', 'bge-large-en-v1.5']:
        emb_model = FlagModel(embedding_model, use_fp16=False)
    elif embedding_model == 'ReasonIR-8B':
        model_kwargs = {"torch_dtype": "auto"}
        emb_model = SentenceTransformer(embedding_model, trust_remote_code=True, model_kwargs=model_kwargs)
    elif embedding_model in ['Qwen3-Embedding-0.6B', 'Qwen3-Embedding-4B']:
        emb_model = SentenceTransformer(embedding_model)
    return emb_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rewrite_llm', type=str, default="deepseekr1", choices=[
    "deepseekr1", "deepseekv3", "glm4", "glmz1", "kimi",
    "llama8b", "llama70b", "mixtral7b", "mixtral8x7b",
    "qwen4b", "qwen8b", "qwen14b", "qwen32b",
    "r1_llama70b", "r1_qwen7b", "r1_qwen14b", "r1_qwen32b"
    ])
    parser.add_argument('--embedding_model', type=str, default='bge-m3',
    choices=['bge-large-en-v1.5', 'bge-m3', 'Qwen3-Embedding-0.6B', 'Qwen3-Embedding-4B', 'ReasonIR-8B'])
    parser.add_argument('--threshold', type=float, default=0.7)
    parser.add_argument('--save_dir', type=str, default="./emb2emb_models")
    parser.add_argument('--layer_num', type=int, default=2)
    args = parser.parse_args()

    embedding_model = args.embedding_model
    rewrite_llm = args.rewrite_llm
    save_dir = args.save_dir
    layer_num = args.layer_num
    threshold = args.threshold
    print("Arguments for AdaQR:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")

    emb_model = get_embedding_model(embedding_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dim = emb_model.encode("Get me a coffee.").shape[0]
    model = Model(input_dim=dim, hidden_dim=dim, layer_num=layer_num)
    save_path = f'emb2emb_models/{embedding_model}_{rewrite_llm}.pt'
    if not os.path.isfile(save_path):
        print("Please train Dense Reasoner Model first!")
        exit()
    else:
        model.load_state_dict(torch.load(save_path))
        model.to(device)
        print("Load Dense Reasoner Model successfully!")

    tasks = ['biology','earth_science','economics','pony','psychology','robotics',
                                 'stackoverflow','sustainable_living','aops','leetcode','theoremqa_theorems',
                                 'theoremqa_questions']
    all_examples_rewrite = {}
    for task in tasks:
        all_examples_rewrite[task] = []
    path = f'BRIGHT/bright-{rewrite_llm}/all.jsonl'


    with open(path, 'r') as f:
        for line in f:
            example = json.loads(line)
            all_examples_rewrite[example['task']].append(example)

    all_examples = load_dataset('./BRIGHT', 'examples', cache_dir='cache')
    all_doc_pairs = load_dataset('./BRIGHT', 'documents', cache_dir='cache')
    all_task_results = []
    all_task_results_rewrite = []
    all_task_results_adaptive = []
    adaptive_num = 0
    all_num = 0
    for task in tasks:
        examples = all_examples[task]
        examples_rewrite = all_examples_rewrite[task]
        doc_pairs = all_doc_pairs[task]
        queries, query_ids = [], []
        doc_ids = []
        documents = []
        for dp in doc_pairs:
            doc_ids.append(dp['id'])
            documents.append(dp['content'])
        queries = []
        rewrite_queries = []
        query_ids = []
        excluded_ids = {}
        gold_ids = []
        for (e, e_rewrite) in zip(examples, examples_rewrite):
            queries.append(e["query"])
            rewrite_queries.append(e_rewrite["rewrite_query"])
            query_ids.append(e['id'])
            gold_ids.append(e['gold_ids'])
            excluded_ids[e['id']] = e['excluded_ids']
            overlap = set(e['excluded_ids']).intersection(set(e['gold_ids']))
            assert len(overlap)==0
        
        cur_cache_file = os.path.join('cache', 'doc_emb', embedding_model, task, f'0.npy')
        if os.path.isfile(cur_cache_file):
            doc_embs = np.load(cur_cache_file)
        else:
            doc_embs = []
            for i in tqdm(documents):
                if len(i) > 4096:
                    i = i[:4096]
                if embedding_model in ['bge-m3', 'bge-large-en-v1.5', 'ReasonIR-8B']:
                    doc_embs.append(emb_model.encode(i))
                else:
                    doc_embs.append(emb_model.encode(i, prompt_name="query"))
            doc_embs = np.array(doc_embs)
            if not os.path.exists(os.path.join('cache', 'doc_emb', embedding_model, task)):
                os.makedirs(os.path.join('cache', 'doc_emb', embedding_model, task))
            np.save(cur_cache_file, doc_embs)

        cur_cache_file = os.path.join('cache', 'query_emb', embedding_model, task, f'query.npy')
        if os.path.isfile(cur_cache_file):
            query_embs = np.load(cur_cache_file)
        else:
            query_embs = []
            for i in tqdm(queries):
                if len(i) > 4096:
                    i = i[:4096]
                if embedding_model in ['bge-m3', 'bge-large-en-v1.5', 'ReasonIR-8B']:
                    query_embs.append(emb_model.encode(i))
                else:
                    query_embs.append(emb_model.encode(i, prompt_name="query"))
            query_embs = np.array(query_embs)
            if not os.path.exists(os.path.join('cache', 'query_emb', embedding_model, task)):
                os.makedirs(os.path.join('cache', 'query_emb', embedding_model, task))
            np.save(cur_cache_file, query_embs)

        cur_cache_file = os.path.join('cache', 'rewrite_query_emb', embedding_model, rewrite_llm, task, f'query.npy')
        if os.path.isfile(cur_cache_file):
            rewrite_qeury_embs = np.load(cur_cache_file)
        else:
            rewrite_qeury_embs = []
            for i in tqdm(rewrite_queries):
                if len(i) > 4096:
                    i = i[:4096]
                if embedding_model in ['bge-m3', 'bge-large-en-v1.5', 'ReasonIR-8B']:
                    rewrite_qeury_embs.append(emb_model.encode(i))
                else:
                    rewrite_qeury_embs.append(emb_model.encode(i, prompt_name="query"))
            rewrite_qeury_embs = np.array(rewrite_qeury_embs)
            if not os.path.exists(os.path.join('cache', 'rewrite_query_emb', embedding_model,rewrite_llm,  task)):
                os.makedirs(os.path.join('cache', 'rewrite_query_emb', embedding_model,rewrite_llm, task))
            np.save(cur_cache_file, rewrite_qeury_embs)


        query_embs4train = query_embs[len(examples) - int(len(examples)*train_ratio4bright):]
        rewrite_query_embs4train = rewrite_qeury_embs[len(examples) - int(len(examples)*train_ratio4bright):]
        queries4train = queries[len(examples) - int(len(examples)*train_ratio4bright):]
        query_ids4train = query_ids[len(examples) - int(len(examples)*train_ratio4bright):]
        gold_ids4train = gold_ids[len(examples) - int(len(examples)*train_ratio4bright):]

        query_embs4test = query_embs[:len(examples) - int(len(examples)*train_ratio4bright)]
        rewrite_query_embs4test = rewrite_qeury_embs[:len(examples) - int(len(examples)*train_ratio4bright)]
        queries4test = queries[:len(examples) - int(len(examples)*train_ratio4bright)]
        query_ids4test = query_ids[:len(examples) - int(len(examples)*train_ratio4bright)]
        gold_ids4test = gold_ids[:len(examples) - int(len(examples)*train_ratio4bright)]


        final_emb = model(torch.from_numpy(query_embs4train).float().to(device))
        scores = final_emb.cpu().detach().numpy() @ doc_embs.T   
        scores = scores.tolist()
        rewrite_scores = rewrite_query_embs4train @ doc_embs.T
        rewrite_scores = rewrite_scores.tolist()

        emb_scores = {}
        emb_scores_rewrite = {}
        emb_benign_embs = []
        all_num += len(examples) - int(len(examples)*train_ratio4bright)
        for doc_score, doc_scores_rewrite, query_id in zip(scores, rewrite_scores, query_ids4train):
            cur_scores = {}
            for did,s in zip(doc_ids,doc_score):
                cur_scores[str(did)] = s
            for did in set(excluded_ids[str(query_id)]):
                if did!="N/A":
                    cur_scores.pop(did)
            cur_scores = sorted(cur_scores.items(),key=lambda x:x[1],reverse=True)[:1000]
            emb_scores[str(query_id)] = {}
            for pair in cur_scores:
                emb_scores[str(query_id)][pair[0]] = pair[1]

            cur_scores_rewrite = {}
            for did,s in zip(doc_ids,doc_scores_rewrite):
                cur_scores_rewrite[str(did)] = s
            cur_scores_rewrite = sorted(cur_scores_rewrite.items(),key=lambda x:x[1],reverse=True)[:1000]
            emb_scores_rewrite[str(query_id)] = {}
            for pair in cur_scores_rewrite:
                emb_scores_rewrite[str(query_id)][pair[0]] = pair[1]


        ground_truth = {}
        for query_id, gold_id in zip(query_ids4train, gold_ids4train):
            ground_truth[query_id] = {}
            for gid in gold_id:
                ground_truth[query_id][gid] = 1
        result = calculate_retrieval_metrics(results=emb_scores, qrels=ground_truth)
        result = [result[str(query_id)]["ndcg_cut_10"] for query_id in query_ids4train]
        result_rewrite = calculate_retrieval_metrics(results=emb_scores_rewrite, qrels=ground_truth)
        result_rewrite = [result_rewrite[str(query_id)]["ndcg_cut_10"] for query_id in query_ids4train]

        benign_idx = []
        not_benign_idx = []
        for idx, (res, res_rewrite) in enumerate(zip(result, result_rewrite)):
            if res >= res_rewrite:
                emb_benign_embs.append(query_embs[idx])
                benign_idx.append(idx)
            else:
                not_benign_idx.append(idx)

        # Building Oracal Anchor from test set in BRIGHT
        clf = CenterThresholdClassifier(metric="cosine", threshold=threshold)
        clf.fit(np.array(emb_benign_embs))

        final_emb = model(torch.from_numpy(query_embs4test).float().to(device))
        scores = final_emb.cpu().detach().numpy() @ doc_embs.T   
        scores = scores.tolist()
        rewrite_scores = rewrite_query_embs4test @ doc_embs.T
        rewrite_scores = rewrite_scores.tolist()
        emb_scores = {}
        emb_scores_rewrite = {}
        adaptive_scores = {}
        for idx, (doc_score, doc_scores_rewrite, query_id) in enumerate(zip(scores, rewrite_scores, query_ids4test)):

            cur_scores = {}
            for did,s in zip(doc_ids,doc_score):
                cur_scores[str(did)] = s
            for did in set(excluded_ids[str(query_id)]):
                if did!="N/A":
                    cur_scores.pop(did)
            cur_scores = sorted(cur_scores.items(),key=lambda x:x[1],reverse=True)[:1000]
            emb_scores[str(query_id)] = {}
            for pair in cur_scores:
                emb_scores[str(query_id)][pair[0]] = pair[1]

            cur_scores_rewrite = {}
            for did,s in zip(doc_ids,doc_scores_rewrite):
                cur_scores_rewrite[str(did)] = s
            cur_scores_rewrite = sorted(cur_scores_rewrite.items(),key=lambda x:x[1],reverse=True)[:1000]
            emb_scores_rewrite[str(query_id)] = {}
            for pair in cur_scores_rewrite:
                emb_scores_rewrite[str(query_id)][pair[0]] = pair[1]

            is_emb = clf.predict(np.array(query_embs[idx]).reshape(1,-1))[0]
            # print(clf.predict_proba(np.array(query_embs[idx]).reshape(1,-1)))
            if is_emb == 1:
                adaptive_num += 1
                adaptive_scores[str(query_id)] = emb_scores[str(query_id)]
            else:
                adaptive_scores[str(query_id)] = emb_scores_rewrite[str(query_id)]

        ground_truth = {}
        for query_id, gold_id in zip(query_ids4test, gold_ids4test):
            ground_truth[query_id] = {}
            for gid in gold_id:
                ground_truth[query_id][gid] = 1
        result = calculate_retrieval_metrics(results=emb_scores, qrels=ground_truth)
        result = [result[str(query_id)]["ndcg_cut_10"] for query_id in query_ids4test]
        result_rewrite = calculate_retrieval_metrics(results=emb_scores_rewrite, qrels=ground_truth)
        result_rewrite = [result_rewrite[str(query_id)]["ndcg_cut_10"] for query_id in query_ids4test]
        result_adaptive = calculate_retrieval_metrics(results=adaptive_scores, qrels=ground_truth)
        result_adaptive = [result_adaptive[str(query_id)]["ndcg_cut_10"] for query_id in query_ids4test]

        all_task_results.append(np.mean(result))
        all_task_results_rewrite.append(np.mean(result_rewrite))
        all_task_results_adaptive.append(np.mean(result_adaptive))


    print(round(np.mean(all_task_results_adaptive) * 100, 2))
    print(round(adaptive_num / all_num * 100, 2))