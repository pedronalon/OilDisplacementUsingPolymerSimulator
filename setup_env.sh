#!/usr/bin/env bash
set -euo pipefail

ENV_DIR=".venv"

echo "1. Criando ambiente virtual em ${ENV_DIR}..."
python3 -m venv "$ENV_DIR"

echo "2. Ativando ambiente e atualizando pip..."
source "${ENV_DIR}/bin/activate"
pip install --upgrade pip

echo "3. Instalando bibliotecas do requirements.txt..."
pip install -r requirements.txt

echo ""
echo "Ambiente pronto! Para ativar antes de rodar seus scripts, use:"
echo "  source ${ENV_DIR}/bin/activate"