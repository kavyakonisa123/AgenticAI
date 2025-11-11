from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from tqdm import tqdm
from qdrant_client import models
from qdrant_client import QdrantClient


faq_text = """Question 1: What is John Sena currently pursuing his PhD in, and at which institution?
Answer 1: John Sena is pursuing a PhD in Artificial Intelligence and Computer Science at the University of Florida College of AI & Cybersecurity. His research focuses on vision-language models for biomedical image analysis.

Question 2: What is the primary research focus of John’s PhD work?
Answer 2: His primary focus is on developing Active Prompt Tuning (APT) and Active Learning + Prompt Tuning (AL+PT) frameworks that use vision-language models to classify microscopy images with minimal expert supervision.

Question 3: What computer vision domain does John primarily work in?
Answer 3: He works in biomedical image analysis, particularly on microscopy images such as cerebellum slides and cellular structures.

Question 4: What conferences has John submitted research papers to?
Answer 4: John has published in IEEE conferences and submitted work to ICLR, focusing on applying vision-language models in microscopy research.

Question 5: What biomedical application areas has John worked on during his PhD?
Answer 5: He has worked on neurodegenerative disease analysis, microglia cell classification, cerebellum morphology studies, and skin lesion classification.

Question 6: What is “Active Prompt Tuning (APT)?”
Answer 6: Active Prompt Tuning is a method that iteratively improves prompts for vision-language models by selecting highly informative image-caption pairs using uncertainty-based sampling.

Question 7: How does John combine active learning with prompt tuning?
Answer 7: He integrates active learning’s uncertainty-based sample selection with iterative prompt refinement to improve vision-language model performance efficiently.

Question 8: What microscopy modalities has John worked with?
Answer 8: He has worked with immunofluorescent-labeled and brightfield microscopy images, particularly cerebellar tissue slides.

Question 9: What academic milestone presentations has John completed?
Answer 9: He completed his Major Area Presentation (MAP) and has presented posters and papers at academic conferences.

Question 10: How does John benchmark VLMs in experiments?
Answer 10: He tests multiple prompting strategies—zero-shot, caption-based, expert-corrected, iterative refinement—measuring accuracy and annotation cost savings.

Question 11: What programming languages is John proficient in?
Answer 11: He is proficient in Python, Java, C++, and CUDA.

Question 12: What deep learning frameworks does John use?
Answer 12: He primarily uses PyTorch, Hugging Face Transformers, and OpenAI GPT models, along with TorchVision and CUDA kernels.

Question 13: What CUDA experience does John have?
Answer 13: He has implemented CUDA kernels for Smith-Waterman and BLAST sequence alignment algorithms, optimizing shared memory and thread blocks.

Question 14: How has John used PyTorch in his research?
Answer 14: He trains CNN, ResNet, and transformer-based models for biomedical image classification and runs experiments with custom loops and metrics.

Question 15: Which enterprise technologies has John worked with?
Answer 15: He has experience with Spring Boot, Hibernate, REST APIs, Gradle, DB2, Oracle, Docker, and enterprise Java systems.

Question 16: What is John’s experience with RAG systems?
Answer 16: He has built RAG systems that use vector embeddings to search through videos, documents, and knowledge bases for relevant results.

Question 17: How has John used transformers in his research?
Answer 17: He has applied transformer models for image-text understanding, microscopy classification, and prompt-driven multimodal learning.

Question 18: What distributed computing environments has John worked on?
Answer 18: He regularly uses HPC clusters, remote GPU servers, and large-scale compute nodes for AI training and testing.

Question 19: What large-scale software development experience does John have?
Answer 19: He has maintained distributed enterprise systems, resolved build issues, handled checksum lock errors, managed Gradle dependency pipelines, and modernized legacy stacks.

Question 20: How did John improve microscopy classification with GPT-4?
Answer 20: He used GPT-4 multimodal reasoning with iterative prompt refinement to improve accuracy while reducing manual labeling.

Question 21: What human-in-the-loop pipeline did John implement?
Answer 21: He used expert corrections on prompts and model outputs, feeding them back into the pipeline for improved classification and reliability.

Question 22: What projects has John completed in cancer detection?
Answer 22: He trained CNN and ResNet-18 models to classify skin lesions into cancer-free, carcinoma, and melanoma categories, achieving 78% accuracy.

Question 23: What is John’s object detection learning path?
Answer 23: He studied and implemented R-CNN, Fast R-CNN, Faster R-CNN, and YOLO (v2–v5) architectures to compare speed vs accuracy in detection tasks.

Question 24: What professional roles has John held?
Answer 24: He has worked as a  AI Engineer Research Assistant, blending enterprise engineering with machine learning research.

Question 25: How did John contribute to fraud prevention with voice AI?
Answer 25: He worked on voice-based authentication systems that reduce call-center fraud using deep learning–based speaker verification.

Question 26: What courses has John been a TA for?
Answer 26: He has been a Teaching Assistant for Digital Image Processing and Computer Architecture courses, assisting with labs, grading, and student support.

Question 27: How does John help students with interview prep?
Answer 27: He conducts mock interviews, creates structured prep plans, and trains students in DSA, system design, and behavioral interview strategies.
"""

clean_faq_text = [i.replace("\n", " ") for i in faq_text.split("\n\n")]
def batch_iterate(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i : i + batch_size]

class EmbedData:

    def __init__(self, 
                 embed_model_name="nomic-ai/nomic-embed-text-v1.5",
                 batch_size=32):
        
        self.embed_model_name = embed_model_name
        self.embed_model = self._load_embed_model()
        self.batch_size = batch_size
        self.embeddings = []

    def _load_embed_model(self):
        embed_model = HuggingFaceEmbedding(model_name=self.embed_model_name,
                                           trust_remote_code=True,
                                           cache_folder='./hf_cache'
                                           )
        return embed_model
    
    def generate_embedding(self, context):
        return self.embed_model.get_text_embedding_batch(context)
    
    def embed(self, contexts):
        self.contexts = contexts
        
        for batch_context in tqdm(batch_iterate(contexts, self.batch_size),
                                  total=len(contexts)//self.batch_size,
                                  desc="Embedding data in batches"):
                                  
            batch_embeddings = self.generate_embedding(batch_context)
            
            self.embeddings.extend(batch_embeddings)



class QdrantVDB:

    def __init__(self, collection_name, vector_dim=768, batch_size=512):
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.vector_dim = vector_dim
        self.define_client()

    def define_client(self):
        self.client = QdrantClient(url="http://localhost:6333",
                                   prefer_grpc=True)
        
    def create_collection(self):
        
        if not self.client.collection_exists(collection_name=self.collection_name):

            self.client.create_collection(collection_name=self.collection_name,
                                          
                                          vectors_config=models.VectorParams(
                                                              size=self.vector_dim,
                                                              distance=models.Distance.DOT,
                                                              on_disk=True),
                                          
                                          optimizers_config=models.OptimizersConfigDiff(
                                                                            default_segment_number=5,
                                                                            indexing_threshold=0)
                                         )
            
    def ingest_data(self, embeddata):
        
        for batch_context, batch_embeddings in tqdm(zip(batch_iterate(embeddata.contexts, self.batch_size), 
                                                        batch_iterate(embeddata.embeddings, self.batch_size)), 
                                                    total=len(embeddata.contexts)//self.batch_size, 
                                                    desc="Ingesting in batches"):
        
            self.client.upload_collection(collection_name=self.collection_name,
                                        vectors=batch_embeddings,
                                        payload=[{"context": context} for context in batch_context])

        self.client.update_collection(collection_name=self.collection_name,
                                    optimizer_config=models.OptimizersConfigDiff(indexing_threshold=20000)
                                    )
        
class Retriever:

    def __init__(self, vector_db, embeddata):
        
        self.vector_db = vector_db
        self.embeddata = embeddata

    def search(self, query):
        query_embedding = self.embeddata.embed_model.get_query_embedding(query)

        # select the top 3 results
        result = self.vector_db.client.search(
            collection_name=self.vector_db.collection_name,
            
            query_vector=query_embedding,
            
            search_params=models.SearchParams(
                quantization=models.QuantizationSearchParams(
                    ignore=True,
                    rescore=True,
                    oversampling=2.0,
                )
            ),
            limit=3,
            timeout=1000,
        )

        context = [dict(data) for data in result]
        combined_prompt = []

        for entry in context[:3]:
            context = entry["payload"]["context"]

            combined_prompt.append(context)

        final_output = "\n\n---\n\n".join(combined_prompt)
        return final_output