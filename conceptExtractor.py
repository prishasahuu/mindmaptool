import spacy
from collections import deque

# READING THE FILE #
nlp = spacy.load("en_core_web_md")

with open("papers/paper2.txt", "r", encoding="utf-8") as f:
    heading = f.readline().strip()
    text = f.read()
    
doc = nlp(text)
heading_doc = nlp(heading)

#print(doc)
print ("this is the heading: " + heading)

heading_words = {token.lemma_.lower() for token in heading_doc}

#----------------CONCEPT EXTRACTOR------------------#
#scoring concepts extracted based on importance
score = 0
concepts = []
temp = ""
test = deque()

for token in doc:
            subtree = list(token.subtree)
    
            if (
                any(t.text in heading_words for t in subtree)
                and any(t.pos_ == "ADJ" for t in subtree)
            ):
                temp = " ".join(t.text for t in subtree)
                test.append(temp)

for token in doc:

    if token.text == "The":

        phrase = [token.text]
        i = token.i + 1

        while i < len(doc):

            current = doc[i]

            #stops at punctuation
            if current.is_punct:
                break

            #keeps capitalized words
            if current.text[0].isupper():
                phrase.append(current.text)

            #keeps connector words commonly found in titles
            elif current.text.lower() in {"of", "the", "and", "for", "to", "in", "on"}:
                phrase.append(current.text)

            else:
                break

            i += 1

        #avoids duplicates
        if len(phrase) > 1:
            title = " ".join(phrase)

            if title not in concepts:
                concepts.append(title)
        
        if len(phrase) <= 3:
            continue
        
        print("Concepts:")
        print(concepts)
        print()
    
    #increasing score for relevant concepts that are in the heading
    if (token.lemma_.lower() in heading_words) and (token in doc): #.lemma filters out any 
        if (token.is_stop):
            continue
        if token.pos_ not in {"PROPN"}:
            continue
        score +=2
        
    #filtering phrases with the specific format PROPN + ADJ + NOUN
    
    if (token.pos_ == "PROPN" and doc[token.i + 1].pos_ == "ADJ" and doc[token.i + 2].pos_ == "NOUN"):
            phrase = (
                token.text + " " +
                doc[token.i + 1].text + " " +
                doc[token.i + 2].text
            )
            print(phrase)
    
            
    if token.pos_ == "NOUN":

        temp = " ".join(t.text for t in token.subtree)
        temp2 = " ".join(t.text for t in token.subtree)
        
        if any(token.pos_ == "PROPN" for token in nlp(temp)):

            if len(temp2.split()) > 3:

                if any(temp in phrase for phrase in test):
                    continue

                # Remove phrases that are contained in temp
                test = [phrase for phrase in test if phrase not in temp]

                test.append(temp)
    
    finalConcepts = []

    for i in range(len(test)):
        temp = test[i]
        keep = True

        for j in range(len(test)):
            if i == j:
                continue

            if temp in test[j]:
                keep = False
                break

            #print(repr(temp))
            #print(repr(test[j]))
        
        if keep:
            finalConcepts.append(temp)
    

print(list(finalConcepts))

#----------------AI PARAPHRASER OF EACH CONCEPT------------------#

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL = os.getenv("MODEL", "gemini-flash-latest")

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)


# Convert extracted concepts into an automatic prompt
concept_input = "\n".join(finalConcepts)

paraphrase_prompt = f"""
You will be provided with phrases extracted from an article.

Your task is to convert each phrase into a concise 3-5 word concept.

Rules:
- Preserve the main meaning of the evidence.
- Do not introduce information that is not present.
- Do not add political bias or assumptions.
- Keep important entities (people, organizations, locations)!! If
a proper noun is mentioned, especially if its a word in {heading_words},
include it. 
- The concept should represent the overall idea, not just a noun.

Return each result in this format:

Evidence: [original phrase] 
Paraphrased Concept: [3-5 word concept]

Here are the extracted phrases:

{concept_input}

Additionally return a separate sentence at the end that, in 10 words,
establishes the main claim of the article, in the following format:
Claim: [insert claim here].

Remember, do not change the phrasing of the evidence. It must stay in its original form.

Scan through all pieces of evidence and paraphrased concepts returned back.
If any contain the same content as claim without providing any new insight,
remove them from the final list of evidence and paraphrased concept provided. 
Additionally, if any phrases that are extracted and their paraphrased content
is the same, in that no new information is provided in the evidence relative
to the concept extracted, remove both the paraphrased concept and the evidence
from the final list.
"""

# Make API call
response = client.models.generate_content(
    model=MODEL,
    contents=paraphrase_prompt
)

# Print output
print(response.text)
response = response.text

# Creates objects of the paraphrased concept and evidence

class Concept:
    def __init__(self, evidence, concept):
        self.evidence = evidence
        self.concept = concept

concepts = []

lines = response.splitlines()

evidence = None

for line in lines:
    if line.startswith("Evidence:"):
        evidence = line[len("Evidence:"):].strip()

    elif line.startswith("Paraphrased Concept:"):
        concept = line[len("Paraphrased Concept:"):].strip()
        concepts.append(Concept(evidence, concept))
        

print(concepts[0].evidence)
print(concepts[0].concept)

from collections import deque

groupedArray = deque()

for concept in concepts:
    doc = nlp(concept.concept)
    placed = False

    for group in groupedArray:
        if any(doc.similarity(nlp(existing.concept)) >= 0.70 for existing in group):
            group.append(concept)
            placed = True
            break

    if not placed:
        groupedArray.append(deque([concept]))

# Print groups
for i, group in enumerate(groupedArray, start=1):
    print(f"\nGroup {i}")

    for item in group:
        print("Evidence :", item.evidence)
        print("Concept  :", item.concept)
        print()
        

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

concept_texts = [c.concept for c in concepts]

embeddings = model.encode(concept_texts)

print (embeddings)

from sklearn.cluster import AgglomerativeClustering
from collections import defaultdict
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

embeddings = model.encode(concept_texts)

clusterer = AgglomerativeClustering(
    metric="cosine",
    linkage="average",
    distance_threshold=0.6,
    n_clusters=None
)

labels = clusterer.fit_predict(embeddings)

clusters = defaultdict(list)

for i, (label, concept) in enumerate(zip(labels, concepts)):
    clusters[label].append((concept, embeddings[i]))

def find_closest_cluster(small_label):

    small_embeddings = [embedding for _, embedding in clusters[small_label]]
    small_centroid = np.mean(small_embeddings, axis=0)

    best_similarity = -1
    closest_label = None

    for other_label, other_cluster in clusters.items():

        if other_label == small_label:
            continue

        if len(other_cluster) <= 2:
            continue

        other_embeddings = [embedding for _, embedding in other_cluster]
        other_centroid = np.mean(other_embeddings, axis=0)

        similarity = cosine_similarity([small_centroid],[other_centroid])[0][0]

        if similarity > best_similarity:
            best_similarity = similarity
            closest_label = other_label

    return closest_label

def merge_clusters(source_label, target_label):
    clusters[target_label].extend(clusters[source_label])
    del clusters[source_label]

small_clusters = list(clusters.keys())

for label in small_clusters:
    if label not in clusters:
        continue

    if len(clusters[label]) <= 2:
        closest = find_closest_cluster(label)

        if closest is not None:
            merge_clusters(label, closest)

for label, cluster in clusters.items():
    print(f"\nGROUP {label}:\n")

    for concept, embedding in cluster:
        print(concept.concept)
        

# DEVELOPING TITLES FOR CLUSTERS

cluster_titles = {}

for cluster_id, cluster in clusters.items():

    # Convert the concepts in this cluster into text for the prompt
    cluster_input = "\n".join(
        concept.concept for concept, _ in cluster
    )

    paraphrase_cluster = f"""
You will be given a group of related phrases that have been clustered based on semantic similarity.

Your task is to generate a single umbrella topic that best describes the shared meaning of the phrases in this cluster.

Requirements:
- Output only the topic title.
- The title should be 3–5 words whenever possible.
- Capture the common theme of the entire cluster, not just the most frequent noun.
- Preserve important named entities (people, organizations, products, locations, events, etc.). If a proper noun appears—especially one from {heading_words}—include it whenever it is central to the cluster.
- Do not introduce new information, assumptions, or interpretations that are not supported by the phrases.
- Do not add political bias, opinions, or speculation.
- Prefer specific, descriptive titles over vague or overly broad ones.
- Make the title specific enough to distinguish this cluster from other clusters in the same document.
- Focus on the unique action, actor, location, or event represented by this cluster.
- Avoid titles that describe the entire article or conflict.
- If the cluster contains only one phrase, return that phrase unchanged.
- Do not include quotation marks, numbering, or explanations.

Cluster:
{cluster_input}
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=paraphrase_cluster
    )

    title = response.text.strip()
    cluster_titles[cluster_id] = title

# Print the generated titles
print("\nGenerated Cluster Titles:\n")

for cluster_id, title in cluster_titles.items():
    print(f"Cluster {cluster_id}: {title}")