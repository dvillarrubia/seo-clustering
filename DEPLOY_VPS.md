# Guia de Despliegue en VPS

## Requisitos del Servidor
- **OS:** Ubuntu 20.04+ o Debian 11+
- **RAM:** Minimo 8GB (recomendado 16GB)
- **CPU:** 2+ cores
- **Disco:** 20GB libres (la imagen Docker pesa ~15GB)
- **Docker:** Version 20.10+
- **Docker Compose:** Version 2.0+

## Archivos Necesarios

Solo necesitas estos archivos:

```
/app/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── clustering_server.py
├── vectorize_keywords.py
├── index.html
├── content-gap-analysis-v2.html
└── topic-map-keywords-multilevel.html
```

## Pasos de Instalacion

### 1. Instalar Docker (si no esta instalado)
```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# Cerrar sesion y volver a entrar
```

### 2. Subir archivos al servidor
```bash
# Desde tu maquina local
scp -r ./archivos_deploy/ usuario@tu-servidor:/app/seo-clustering/
```

### 3. Construir y levantar
```bash
cd /app/seo-clustering
docker-compose up -d --build
```

### 4. Verificar que funciona
```bash
# Esperar 2-3 minutos para que cargue el modelo
docker-compose ps
# Debe mostrar: STATUS = healthy

# Probar endpoints
curl http://localhost:5000/health
curl http://localhost:5000/
```

## Configuracion Opcional

### Usar Ollama para nombres de clusters con IA
```bash
# Copiar y editar .env
cp .env.example .env
nano .env

# Configurar:
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=llama3.1:8b
```

### Exponer en puerto 80 con Nginx
```nginx
server {
    listen 80;
    server_name tu-dominio.com;

    location / {
        proxy_pass http://localhost:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 300s;
    }
}
```

## Comandos Utiles

```bash
# Ver logs
docker-compose logs -f

# Reiniciar
docker-compose restart

# Parar
docker-compose down

# Reconstruir (si cambias codigo)
docker-compose up -d --build
```

## Troubleshooting

### Error: Container reiniciando constantemente
```bash
# Ver logs detallados
docker-compose logs --tail=100
```

### Error: Puerto 5000 ocupado
```bash
# Cambiar puerto en docker-compose.yml
ports:
  - "8080:5000"  # Usar puerto 8080 en vez de 5000
```

### Error: Sin memoria
El modelo de embeddings necesita ~4GB de RAM. Asegurate de tener suficiente memoria disponible.

## URLs de la Aplicacion

- **Index:** http://tu-servidor:5000/
- **Clustering Multinivel:** http://tu-servidor:5000/topic-map-keywords-multilevel.html
- **Content Gap V2:** http://tu-servidor:5000/content-gap-analysis-v2.html
- **Health Check:** http://tu-servidor:5000/health

## Tiempo de Build

- Primera vez: ~15-20 minutos (descarga dependencias + modelo)
- Siguientes builds: ~30 segundos (usa cache de Docker)
