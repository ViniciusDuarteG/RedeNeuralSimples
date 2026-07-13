import numpy as np

np.random.seed(42)

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)

print("Entradas:", X)
print("Saídas esperadas:", y)

def neuronio(x, peso, bias):
    return x * peso + bias

def calcular_erro(y_real, y_previsto):
    return np.mean((y_real - y_previsto) ** 2)

def calcular_gradientes(X, y_real, y_previsto):
    diferenca = y_previsto - y_real

    gradiente_peso = 2 * np.mean(X * diferenca)
    gradiente_bias = 2 * np.mean(diferenca)

    return gradiente_peso, gradiente_bias

peso = np.random.randn()
bias = np.random.randn()

taxa_aprendizado = 0.01
epocas = 1000

print("\nPeso inicial:", peso)
print("Bias inicial:", bias)

historico_erros = []

for epoca in range(epocas):

    # Forward propagation: faz as previsões
    previsoes = neuronio(X, peso, bias)

    # Calcula o erro
    erro = calcular_erro(y, previsoes)

    # Salva o erro para análise
    historico_erros.append(erro)

    # Calcula os gradientes
    gradiente_peso, gradiente_bias = calcular_gradientes(
        X,
        y,
        previsoes
    )

    # Atualiza o peso e o bias
    peso = peso - taxa_aprendizado * gradiente_peso
    bias = bias - taxa_aprendizado * gradiente_bias

    # Mostra o progresso a cada 100 épocas
    if epoca % 100 == 0:
        print(
            f"Época: {epoca:4d} | "
            f"Erro: {erro:.8f} | "
            f"Peso: {peso:.6f} | "
            f"Bias: {bias:.6f}"
        )

print("\nTreinamento finalizado!")

print(f"Peso aprendido: {peso:.6f}")
print(f"Bias aprendido: {bias:.6f}")
print(f"Erro final: {historico_erros[-1]:.8f}")

previsoes_finais = neuronio(X, peso, bias)

print("\nComparação:")

for entrada, esperado, previsto in zip(X, y, previsoes_finais):
    print(
        f"Entrada: {entrada:.0f} | "
        f"Esperado: {esperado:.2f} | "
        f"Previsto: {previsto:.2f}"
    )

nova_entrada = 10
resultado = neuronio(nova_entrada, peso, bias)

print("\nTeste com uma nova entrada:")
print(f"Entrada: {nova_entrada}")
print(f"Previsão do neurônio: {resultado:.2f}")
print(f"Resultado esperado: {nova_entrada * 2}")