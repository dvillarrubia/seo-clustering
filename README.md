# SEO Clustering - Topic Map

Sistema de clustering semantico para SEO usando embeddings de texto, UMAP y visualizacion interactiva con D3.js.

## Caracteristicas

- **Clustering Multinivel de Keywords**: Agrupa keywords semanticamente similares en dos niveles
- **Content Gap Analysis V2**: Analiza gaps de contenido contra multiples competidores
- **Refuerzo de Clusters SEO**: Identifica keywords huerfanas y oportunidades de contenido
- **Embeddings en Espanol**: Modelo optimizado para texto en espanol (768 dimensiones)
- **Visualizacion Interactiva**: Graficos de burbujas con D3.js
- **API REST**: Endpoints para integracion con otras herramientas

## Requisitos

- Docker 20.10+
- Docker Compose 2.0+
- 8GB RAM minimo (recomendado 16GB)
- 20GB disco libre

## Instalacion Rapida

```bash
# Clonar repositorio
git clone https://github.com/TU_USUARIO/seo-clustering.git
cd seo-clustering

# Levantar con Docker
docker-compose up -d --build

# Esperar 2-3 minutos y verificar
docker-compose ps
curl http://localhost:5000/health
```

## URLs

| Herramienta | URL |
|-------------|-----|
| Index | http://localhost:5000/ |
| Clustering Multinivel | http://localhost:5000/topic-map-keywords-multilevel.html |
| Content Gap V2 | http://localhost:5000/content-gap-analysis-v2.html |
| Refuerzo de Clusters | http://localhost:5000/cluster-reinforcement.html |
| Health Check | http://localhost:5000/health |

## Configuracion Opcional (LLM para nombres de clusters)

```bash
# Copiar configuracion
cp .env.example .env

# Editar para usar Ollama
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=llama3.1:8b

# O para usar OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=tu-api-key
OPENAI_MODEL=gpt-4o-mini
```

## Comandos Utiles

```bash
# Ver logs
docker-compose logs -f

# Reiniciar
docker-compose restart

# Parar
docker-compose down

# Reconstruir
docker-compose up -d --build
```

## Stack Tecnologico

- **Backend**: Python 3.11, Flask, Gunicorn
- **ML/NLP**: Sentence Transformers, UMAP, HDBSCAN, scikit-learn
- **Frontend**: HTML5, D3.js v7, React 18
- **Modelo**: hiiamsid/sentence_similarity_spanish_es (768D)

## Tiempo de Build

- Primera vez: ~15-20 minutos (descarga dependencias + modelo de 1.5GB)
- Siguientes builds: ~30 segundos (usa cache)

## Troubleshooting

### Container reiniciando
```bash
docker-compose logs --tail=100
```

### Puerto ocupado
Editar `docker-compose.yml`:
```yaml
ports:
  - "8080:5000"  # Cambiar puerto
```

### Sin memoria
El modelo necesita ~4GB RAM. Verificar memoria disponible.

## Licencia

MIT
