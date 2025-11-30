import os
os.environ['HF_ENDPOINT'] = "http://huggingface.proxy"
os.environ["HF_HUB_DISABLE_XET"] = '1'
os.environ["CUDA_LAUNCH_BLOCKING"] = '1'

import numpy as np
import re
import json
import pickle
import requests
from abc import ABC, abstractmethod
from collections import Counter
from tqdm import tqdm
from datasets import load_dataset
from pathlib import Path

try:
    from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
    from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_anthropic import ChatAnthropic
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

from langchain_core.prompts import PromptTemplate


# ============================================
# 1. Configuration
# ============================================

class ModelConfig:
    """Конфигурация моделей"""
    
    def __init__(self, 
                 embedding_model_type="huggingface",  # "huggingface", "openai", "cohere"
                 embedding_model_name="sentence-transformers/all-mpnet-base-v2",
                 llm_model_type="huggingface",  # "huggingface", "openai", "anthropic", "groq"
                 llm_model_name="microsoft/DialoGPT-medium",
                 api_key=None,
                 hf_model_device="cuda",  # "cpu", "cuda", "auto"
                 hf_llm_max_length=512,
                 openai_base_url=None):
        
        self.embedding_model_type = embedding_model_type
        self.embedding_model_name = embedding_model_name
        self.llm_model_type = llm_model_type
        self.llm_model_name = llm_model_name
        self.api_key = api_key
        self.hf_model_device = hf_model_device
        self.hf_llm_max_length = hf_llm_max_length
        self.openai_base_url = openai_base_url


# ============================================
# 2. DataLoader Abstraction
# ============================================

class BaseDataLoader(ABC):
    """Абстрактный класс для загрузки данных"""
    
    @abstractmethod
    def load_data(self):
        """Загружает данные и возвращает список словарей"""
        pass
    
    @abstractmethod
    def get_query(self, sample):
        """Возвращает запрос из sample"""
        pass
    
    @abstractmethod
    def get_answer(self, sample):
        """Возвращает правильный ответ из sample"""
        pass
    
    @abstractmethod
    def get_chunks(self, sample):
        """Возвращает список чанков из sample"""
        pass
    
    @abstractmethod
    def get_support_indices(self, sample):
        """Возвращает индексы релевантных чанков"""
        pass


class MirageDataLoader(BaseDataLoader):
    """DataLoader для MIRAGE dataset"""
    
    def load_data(self):
        ds = load_dataset("nlpai-lab/MIRAGE", split="train")
        return [dict(row) for row in ds]
    
    def get_query(self, sample):
        return sample["query"]
    
    def get_answer(self, sample):
        return sample["answer"]
    
    def get_chunks(self, sample):
        return sample["doc_pool"]["doc_chunk"]
    
    def get_support_indices(self, sample):
        support = sample["doc_pool"]["support"]
        return [i for i, s in enumerate(support) if s == 1]


# ============================================
# 3. Model Providers
# ============================================

class EmbeddingProvider:
    """Провайдер для эмбеддинг моделей"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = self._initialize_embedding_model()
    
    def _initialize_embedding_model(self):
        if self.config.embedding_model_type == "huggingface":
            if not HF_AVAILABLE:
                raise ImportError("HuggingFace not available. Install with: pip install transformers torch")
            
            return HuggingFaceEmbeddings(
                model_name=self.config.embedding_model_name,
                model_kwargs={"device": self.config.hf_model_device}
            )
        
        elif self.config.embedding_model_type == "openai":
            if not self.config.api_key:
                raise ValueError("OpenAI API key is required for OpenAI embeddings")
            
            return OpenAIEmbeddings(
                model=self.config.embedding_model_name,
                openai_api_key=self.config.api_key,
                base_url=self.config.openai_base_url
            )
        
        elif self.config.embedding_model_type == "cohere":
            try:
                from langchain_cohere import CohereEmbeddings
                if not self.config.api_key:
                    raise ValueError("Cohere API key is required for Cohere embeddings")
                
                return CohereEmbeddings(
                    model=self.config.embedding_model_name,
                    cohere_api_key=self.config.api_key
                )
            except ImportError:
                raise ImportError("Cohere not available. Install with: pip install langchain-cohere")
        
        else:
            raise ValueError(f"Unsupported embedding model type: {self.config.embedding_model_type}")
    
    def embed_documents(self, texts):
        return self.model.embed_documents(texts)


class LLMProvider:
    """Провайдер для LLM моделей"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = self._initialize_llm()
    
    def _initialize_llm(self):
        if self.config.llm_model_type == "huggingface":
            if not HF_AVAILABLE:
                raise ImportError("HuggingFace not available. Install with: pip install transformers torch")
            
            # Инициализация HuggingFace модели
            tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model_name,
                torch_dtype="auto",
                device_map=self.config.hf_model_device
            )
            print(model.device)
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_length=self.config.hf_llm_max_length,
                temperature=0.1,
                do_sample=True
            )
            
            return HuggingFacePipeline(pipeline=pipe)
        
        elif self.config.llm_model_type == "openai":
            if not self.config.api_key:
                raise ValueError("OpenAI API key is required for OpenAI models")
            
            return ChatOpenAI(
                model=self.config.llm_model_name,
                openai_api_key=self.config.api_key,
                base_url=self.config.openai_base_url
            )
        
        elif self.config.llm_model_type == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic
                if not self.config.api_key:
                    raise ValueError("Anthropic API key is required for Anthropic models")
                
                return ChatAnthropic(
                    model=self.config.llm_model_name,
                    anthropic_api_key=self.config.api_key
                )
            except ImportError:
                raise ImportError("Anthropic not available. Install with: pip install langchain-anthropic")
        
        elif self.config.llm_model_type == "groq":
            try:
                from langchain_groq import ChatGroq
                if not self.config.api_key:
                    raise ValueError("Groq API key is required for Groq models")
                
                return ChatGroq(
                    model=self.config.llm_model_name,
                    groq_api_key=self.config.api_key
                )
            except ImportError:
                raise ImportError("Groq not available. Install with: pip install langchain-groq")
        
        else:
            raise ValueError(f"Unsupported LLM model type: {self.config.llm_model_type}")
    
    def invoke(self, text):
        return self.model.invoke(text).content if hasattr(self.model.invoke(text), 'content') else self.model.invoke(text)


# ============================================
# 4. Embedding Database
# ============================================

class EmbeddingDatabase:
    """База данных для хранения эмбеддингов"""
    
    def __init__(self, db_path="embeddings_db.pkl"):
        self.db_path = Path(db_path)
        self.data = {}
    
    def save_embeddings(self, dataset_name, queries, chunks, query_embeddings, chunk_embeddings, model_config):
        """Сохраняет эмбеддинги в базу данных"""
        if dataset_name not in self.data:
            self.data[dataset_name] = {}
        
        self.data[dataset_name]["queries"] = queries
        self.data[dataset_name]["chunks"] = chunks
        self.data[dataset_name]["query_embeddings"] = query_embeddings
        self.data[dataset_name]["chunk_embeddings"] = chunk_embeddings
        self.data[dataset_name]["model_config"] = model_config.__dict__
        
        self._save_to_disk()
    
    def get_embeddings(self, dataset_name):
        """Получает эмбеддинги из базы данных"""
        if dataset_name not in self.data:
            raise ValueError(f"Dataset {dataset_name} not found in database")
        return self.data[dataset_name]
    
    def dataset_exists(self, dataset_name, current_config=None):
        """Проверяет, существует ли dataset в базе и соответствует ли конфигурации"""
        if dataset_name not in self.data:
            return False
        
        if current_config is None:
            return True
        
        # Проверяем, совпадает ли конфигурация модели
        saved_config = self.data[dataset_name].get("model_config", {})
        current_config_dict = current_config.__dict__
        
        # Сравниваем только важные параметры
        important_keys = ["embedding_model_type", "embedding_model_name"]
        for key in important_keys:
            if saved_config.get(key) != current_config_dict.get(key):
                return False
        
        return True
    
    def _save_to_disk(self):
        """Сохраняет данные на диск"""
        with open(self.db_path, 'wb') as f:
            pickle.dump(self.data, f)
    
    def load_from_disk(self):
        """Загружает данные с диска"""
        if self.db_path.exists():
            with open(self.db_path, 'rb') as f:
                self.data = pickle.load(f)


# ============================================
# 5. Embedding Service
# ============================================

class EmbeddingService:
    """Сервис для работы с эмбеддингами"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.embedder = EmbeddingProvider(config)
        self.db = EmbeddingDatabase()
        self.db.load_from_disk()
    
    def compute_embeddings(self, data_loader, dataset_name, force_recompute=False):
        """Вычисляет и сохраняет эмбеддинги для датасета"""
        
        # Проверяем, есть ли уже эмбеддинги с той же конфигурацией
        if not force_recompute and self.db.dataset_exists(dataset_name, self.config):
            print(f"Embeddings for {dataset_name} already exist in database")
            return self.db.get_embeddings(dataset_name)
        
        print(f"Computing embeddings for {dataset_name}...")
        dataset = data_loader.load_data()
        
        # Собираем все тексты для эмбеддинга
        all_texts = []
        queries = []
        all_chunks = []
        
        for sample in tqdm(dataset[:10], desc="Preparing texts"):
            query = data_loader.get_query(sample)
            chunks = data_loader.get_chunks(sample)
            
            queries.append(query)
            all_chunks.append(chunks)
            all_texts.append(query)
            all_texts.extend(chunks)
        
        # Вычисляем эмбеддинги батчами для больших датасетов
        print("Computing embeddings...")
        
        # Разбиваем на батчи для избежания переполнения памяти
        batch_size = 1024
        embeddings = []
        
        for i in tqdm(range(0, len(all_texts), batch_size), desc="Embedding batches"):
            batch_texts = all_texts[i:i + batch_size]
            batch_embeddings = self.embedder.embed_documents(batch_texts)
            embeddings.extend(batch_embeddings)
        
        embeddings = np.array(embeddings)
        
        # Разделяем эмбеддинги на запросы и чанки
        query_embeddings = []
        chunk_embeddings_list = []
        
        idx = 0
        for i, chunks in enumerate(all_chunks):
            query_embeddings.append(embeddings[idx])
            idx += 1
            
            chunk_embs = embeddings[idx:idx + len(chunks)]
            chunk_embeddings_list.append(chunk_embs)
            idx += len(chunks)
        
        # Сохраняем в базу данных
        self.db.save_embeddings(
            dataset_name=dataset_name,
            queries=queries,
            chunks=all_chunks,
            query_embeddings=query_embeddings,
            chunk_embeddings=chunk_embeddings_list,
            model_config=self.config
        )
        
        print(f"Embeddings for {dataset_name} saved successfully!")
        return self.db.get_embeddings(dataset_name)


# ============================================
# 6. Metrics Utils
# ============================================

def normalize(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())

def exact_match(pred, golds):
    p = normalize(pred)
    return int(any(p == normalize(g) for g in golds))

def f1(pred, golds):
    def f1_pair(p, g):
        p, g = normalize(p).split(), normalize(g).split()
        if not p or not g:
            return 0
        common = Counter(p) & Counter(g)
        same = sum(common.values())
        if same == 0:
            return 0
        precision = same / len(p)
        recall = same / len(g)
        return 2 * precision * recall / (precision + recall)
    return max(f1_pair(pred, g) for g in golds)

def recall_at_k(sorted_idx, support_idx, k):
    return int(any(i in support_idx for i in sorted_idx[:k]))

def mrr(sorted_idx, support_idx):
    for rank, idx in enumerate(sorted_idx, start=1):
        if idx in support_idx:
            return 1 / rank
    return 0.0


# ============================================
# 7. RAG Evaluator
# ============================================

class RAGEvaluator:
    """Универсальный оценщик RAG систем"""
    
    def __init__(self, config=None):
        self.config = config or ModelConfig()
        self.llm = LLMProvider(self.config)
        self.embedding_service = EmbeddingService(self.config)
        self.prompt = PromptTemplate.from_template(
            """You are a helpful QA system.

Context:
{context}

Question: {question}

Answer:"""
        )
    
    def evaluate(self, data_loader, dataset_name, k=5, force_recompute=False):
        """Полная оценка RAG системы"""
        
        # Получаем или вычисляем эмбеддинги
        embeddings_data = self.embedding_service.compute_embeddings(
            data_loader, dataset_name, force_recompute
        )
        
        queries = embeddings_data["queries"]
        all_chunks = embeddings_data["chunks"]
        query_embeddings = embeddings_data["query_embeddings"]
        chunk_embeddings_list = embeddings_data["chunk_embeddings"]
        
        # Загружаем оригинальные данные для метрик
        dataset = data_loader.load_data()
        
        # Инициализируем метрики
        rec1 = rec5 = 0
        total_mrr = total_em = total_f1 = 0
        
        for i, sample in enumerate(tqdm(dataset, desc="Evaluating")):
            query_emb = query_embeddings[i]
            chunk_embs = chunk_embeddings_list[i]
            chunks = all_chunks[i]
            
            support_idx = data_loader.get_support_indices(sample)
            gold = data_loader.get_answer(sample)
            
            # Вычисляем схожесть
            sims = chunk_embs @ query_emb / (np.linalg.norm(chunk_embs, axis=1) * np.linalg.norm(query_emb))
            sorted_idx = np.argsort(-sims)
            
            # Retrieval metrics
            rec1 += recall_at_k(sorted_idx, support_idx, 1)
            rec5 += recall_at_k(sorted_idx, support_idx, 5)
            total_mrr += mrr(sorted_idx, support_idx)
            
            # Top-k context
            top_chunks = [chunks[i] for i in sorted_idx[:k]]
            context = "\n\n".join(top_chunks)
            
            # Generation
            llm_input = self.prompt.format(context=context, question=queries[i])
            pred = self.llm.invoke(llm_input).strip()
            
            # QA metrics
            total_em += exact_match(pred, gold)
            total_f1 += f1(pred, gold)
        
        n = len(dataset)
        return {
            "recall@1": rec1 / n,
            "recall@5": rec5 / n,
            "MRR": total_mrr / n,
            "EM": total_em / n,
            "F1": total_f1 / n
        }


# ============================================
# 8. Preset Configurations
# ============================================

class ModelConfigs:
    """Предустановленные конфигурации моделей"""
    
    @staticmethod
    def hf_cpu_config():
        """Конфигурация для HuggingFace на CPU"""
        return ModelConfig(
            embedding_model_type="huggingface",
            embedding_model_name="sentence-transformers/all-mpnet-base-v2",
            llm_model_type="huggingface",
            llm_model_name="microsoft/DialoGPT-medium",
            hf_model_device="cpu",
            hf_llm_max_length=256
        )
    
    @staticmethod
    def hf_gpu_config():
        """Конфигурация для HuggingFace на GPU"""
        return ModelConfig(
            embedding_model_type="huggingface",
            embedding_model_name="sentence-transformers/all-mpnet-base-v2",
            llm_model_type="huggingface",
            llm_model_name="microsoft/DialoGPT-medium",
            hf_model_device="cuda",
            hf_llm_max_length=8192
        )
    
    @staticmethod
    def hf_auto_config():
        """Конфигурация для HuggingFace с автоматическим выбором устройства"""
        return ModelConfig(
            embedding_model_type="huggingface",
            embedding_model_name="sentence-transformers/all-mpnet-base-v2",
            llm_model_type="huggingface",
            llm_model_name="microsoft/DialoGPT-medium",
            hf_model_device="auto",
            hf_llm_max_length=512
        )
    
    @staticmethod
    def openai_config(api_key, model="gpt-3.5-turbo", embedding_model="text-embedding-3-small", base_url=None):
        """Конфигурация для OpenAI API"""
        return ModelConfig(
            embedding_model_type="openai",
            embedding_model_name=embedding_model,
            llm_model_type="openai",
            llm_model_name=model,
            api_key=api_key,
            openai_base_url=base_url
        )
    
    @staticmethod
    def anthropic_config(api_key, model="claude-3-haiku-20240307"):
        """Конфигурация для Anthropic API"""
        return ModelConfig(
            embedding_model_type="huggingface",  # Anthropic не предоставляет embeddings
            embedding_model_name="sentence-transformers/all-mpnet-base-v2",
            llm_model_type="anthropic",
            llm_model_name=model,
            api_key=api_key
        )
    
    @staticmethod
    def groq_config(api_key, model="llama-3.1-8b-instant"):
        """Конфигурация для Groq API"""
        return ModelConfig(
            embedding_model_type="huggingface",  # Groq не предоставляет embeddings
            embedding_model_name="sentence-transformers/all-mpnet-base-v2",
            llm_model_type="groq",
            llm_model_name=model,
            api_key=api_key
        )


# ============================================
# 9. Utility Functions
# ============================================

def install_dependencies():
    """Установка необходимых зависимостей"""
    import subprocess
    import sys
    
    dependencies = [
        "transformers",
        "torch",
        "datasets",
        "tqdm",
        "scikit-learn",
        "langchain-huggingface",
        "langchain-openai",
        "langchain-anthropic",
        "langchain-groq",
        "langchain-cohere"
    ]
    
    for package in dependencies:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ Установлен {package}")
        except subprocess.CalledProcessError:
            print(f"✗ Ошибка установки {package}")

def check_gpu_availability():
    """Проверка доступности GPU"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ GPU доступен: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print("✗ GPU не доступен, используется CPU")
            return False
    except ImportError:
        print("✗ PyTorch не установлен")
        return False


# ============================================
# 10. Main execution
# ============================================

if __name__ == "__main__":
    # Установка зависимостей (раскомментируйте при необходимости)
    # install_dependencies()
    
    print("Доступные конфигурации:")
    print("1. HuggingFace CPU")
    print("2. HuggingFace GPU")
    print("3. HuggingFace Auto")
    print("4. OpenAI API")
    print("5. Anthropic API") 
    print("6. Groq API")
    
    choice = input("Выберите конфигурацию (1-6): ").strip()
    
    if choice == "1":
        config = ModelConfigs.hf_cpu_config()
    elif choice == "2":
        config = ModelConfigs.hf_gpu_config()
    elif choice == "3":
        config = ModelConfigs.hf_auto_config()
    elif choice == "4":
        api_key = input("Введите OpenAI API key: ").strip()
        model = input("Введите модель (по умолчанию: gpt-3.5-turbo): ").strip() or "gpt-3.5-turbo"
        config = ModelConfigs.openai_config(api_key=api_key, model=model)
    elif choice == "5":
        api_key = input("Введите Anthropic API key: ").strip()
        model = input("Введите модель (по умолчанию: claude-3-haiku-20240307): ").strip() or "claude-3-haiku-20240307"
        config = ModelConfigs.anthropic_config(api_key=api_key, model=model)
    elif choice == "6":
        api_key = input("Введите Groq API key: ").strip()
        model = input("Введите модель (по умолчанию: llama-3.1-8b-instant): ").strip() or "llama-3.1-8b-instant"
        config = ModelConfigs.groq_config(api_key=api_key, model=model)
    else:
        print("Используется конфигурация по умолчанию (HuggingFace Auto)")
        config = ModelConfigs.hf_auto_config()
    
    # Проверка GPU
    if choice in ["2", "3"]:
        check_gpu_availability()
    
    # Инициализация оценщика
    evaluator = RAGEvaluator(config)
    
    # Оценка на MIRAGE dataset
    print("Evaluating on MIRAGE dataset...")
    mirage_loader = MirageDataLoader()
    results = evaluator.evaluate(mirage_loader, "mirage")
    
    print("\n===== MIRAGE RAG RESULTS =====")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")
