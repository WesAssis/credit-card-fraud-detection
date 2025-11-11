# Testes do Projeto

Este diretório contém os testes unitários e de integração para o projeto de detecção de fraude em cartões de crédito.

## Estrutura dos Testes

- `conftest.py` - Configuração do pytest e fixtures compartilhados
- `test_data_processing.py` - Testes para o módulo de processamento de dados
- `test_feature_engineering.py` - Testes para engenharia de features (TODO)
- `test_model_training.py` - Testes para treinamento de modelos (TODO)
- `test_evaluation.py` - Testes para avaliação de modelos (TODO)

## Como Executar os Testes

### Instalar Dependências de Teste
```bash
pip install pytest pytest-cov
```

### Executar Todos os Testes
```bash
pytest tests/
```

### Executar Testes com Coverage
```bash
pytest tests/ --cov=src --cov-report=html
```

### Executar Teste Específico
```bash
pytest tests/test_data_processing.py
```

### Executar Teste Específico com Verbose
```bash
pytest tests/test_data_processing.py -v
```

## Estrutura dos Testes

Cada módulo de teste segue o padrão:

1. **Fixtures** - Dados e configurações reutilizáveis para testes
2. **Testes Unitários** - Testam funções/métodos individuais
3. **Testes de Integração** - Testam interação entre componentes
4. **Testes de Erro** - Verificam comportamento com entradas inválidas

## Cobertura de Testes

O projeto visa manter cobertura de testes acima de 80% para garantir qualidade e confiabilidade do código.

## Contribuindo

Ao adicionar novos recursos, sempre inclua testes correspondentes:

1. Testes para casos de sucesso
2. Testes para casos de erro
3. Testes de edge cases
4. Documentação dos testes