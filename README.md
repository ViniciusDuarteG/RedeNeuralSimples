# Linha de aprendizado — neurônio linear

Projeto único organizado em três etapas:

1. Uma entrada aprendendo `y = 2x`.
2. Peso, bias e dados com ruído aprendendo `y ≈ 3x + 5`.
3. Duas entradas com normalização.

Todas usam o mesmo `NeuronioLinear`, implementado apenas com NumPy. O programa
salva checkpoints para continuar o treinamento e gera uma curva de erro após
cada etapa, além de uma comparação geral.

## Executar

```bash
python3 -m pip install -r requirements.txt
python3 main.py
```

Os checkpoints são criados em `modelos/` e os gráficos em `resultado/`.

