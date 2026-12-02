# CardioAgent-Ops
Plateforme microservices conteneurisee pour l'analyse cardio-acoustique.

## Infrastructure Docker

Si `.env` n'existe pas, copiez `.env.example` vers `.env`; sinon, ajoutez-y
uniquement les variables manquantes. Lancez ensuite `docker compose up --build`.
Le Compose racine est la configuration de reference; les anciens fichiers
Compose imbriques l'incluent pour eviter des stacks divergentes.

Le modele Ollama n'est pas telecharge au demarrage. Apres le lancement, tirez
manuellement le modele configure dans `LLM_MODEL`, par exemple :

```powershell
docker compose exec llm-server ollama pull llama3.2:3b
```

Seule l'API Gateway est publiee sur le port hote `GATEWAY_PORT`. Qdrant,
Ollama, l'orchestrateur, le moteur audio et MLflow restent sur le reseau Docker.

## Initialisation de Qdrant avec les documents ESC

`vector-db-init` est un job ponctuel, distinct du serveur Qdrant officiel. Il
est opt-in avec le profil Compose `init` et ne se lance pas avec un simple
`docker compose up`. Il attend que Qdrant soit healthy, verifie la collection
`esc_guidelines`, puis indexe les documents ESC et termine avec un code de
sortie non nul en cas d'echec.

Avant l'initialisation, un clone doit contenir
`vector-db/data/esc_guidelines.json` et le modele
`sentence-transformers/all-MiniLM-L6-v2` (revision configuree par
`EMBEDDING_MODEL_REVISION`) doit etre disponible dans le cache Hugging Face
local. Par defaut, le cache monte en lecture seule est `.cache/huggingface`;
configurez `HF_CACHE_DIR` si le modele se trouve ailleurs. Le job et
l'Orchestrator chargent le modele en mode local uniquement : ils ne le
telechargent pas. La dimension attendue est 384 et la distance Qdrant est
`COSINE`.

Initialisation apres le demarrage de Docker :

```powershell
docker compose up -d vector-db
docker compose --profile init run --build --rm vector-db-init
docker compose up -d agent-orchestrator
docker compose exec agent-orchestrator python -c "from qdrant_client import QdrantClient; c=QdrantClient(url='http://vector-db:6333'); x=c.get_collection('esc_guidelines'); print('points:', x.points_count, 'vectors:', x.config.params.vectors)"
```

Apres une modification des documents ESC ou du modele/revision, relancez
`docker compose --profile init run --rm vector-db-init`. Les IDs stables et les
empreintes de contenu permettent de completer une indexation partielle, de
mettre a jour les documents modifies et d'eviter de recalculer les embeddings
inchanges. Les points absents du fichier source ne sont pas supprimes
automatiquement.

Pour des deploiements reproductibles, configurez `EMBEDDING_MODEL_REVISION`
avec un commit Hugging Face immuable plutot qu'une branche mutable telle que
`main`.

Le job echoue explicitement si Qdrant est indisponible, si le fichier ESC est
invalide, si le modele n'est pas present localement ou si la collection
existante a une dimension ou une distance incompatible. Il ne supprime ni ne
recree une collection incompatible. Corrigez la cause, puis relancez le job.
