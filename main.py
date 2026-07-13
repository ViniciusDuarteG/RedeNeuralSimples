from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modelo import NeuronioLinear

ID_EXECUCAO = datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def separar_treino_teste(
    entradas: np.ndarray,
    saidas: np.ndarray,
    proporcao_teste: float = 0.3,
    seed: int = 42,
):
    entradas = np.asarray(entradas, dtype=float)
    saidas = np.asarray(saidas, dtype=float)

    gerador = np.random.default_rng(seed)
    indices = gerador.permutation(len(saidas))

    quantidade_teste = max(
        1,
        int(np.ceil(len(saidas) * proporcao_teste)),
    )

    indices_teste = indices[:quantidade_teste]
    indices_treino = indices[quantidade_teste:]

    return (
        entradas[indices_treino],
        entradas[indices_teste],
        saidas[indices_treino],
        saidas[indices_teste],
    )


def executar_etapa(
    numero: int,
    titulo: str,
    entradas: np.ndarray,
    saidas: np.ndarray,
    novos_dados: np.ndarray,
    modelo: NeuronioLinear,
) -> NeuronioLinear:
    checkpoint = (
        Path(__file__).parent
        / "modelos"
        / f"modelo_etapa_{numero}.npz"
    )

    if checkpoint.exists():
        modelo.carregar(checkpoint)
        print(f"\nContinuando modelo: {checkpoint}")

    modelo.treinar(entradas, saidas)
    modelo.salvar(checkpoint)

    previsoes = modelo.prever(entradas)
    nova_previsao = modelo.prever(novos_dados)

    print(f"\n{titulo}")
    print(f"Pesos: {np.array2string(modelo.pesos, precision=4)}")
    print(f"Bias: {modelo.bias:.4f}")
    print(f"Erro final: {modelo.historico_erros[-1]:.8f}")
    print(f"Previsões do treino: {np.array2string(previsoes, precision=2)}")
    print(f"Nova previsão: {np.array2string(nova_previsao, precision=2)}")

    imagem = salvar_curva(numero, titulo, modelo)
    print(f"Curva salva em: {imagem}")

    return modelo


def salvar_curva(numero: int, titulo: str, modelo: NeuronioLinear) -> Path:
    destino = (
        Path(__file__).parent
        / "resultado"
        / f"curva_aprendizado_{numero}_{ID_EXECUCAO}.png"
    )
    destino.parent.mkdir(exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.semilogy(modelo.historico_erros)
    plt.title(titulo)
    plt.xlabel("Época")
    plt.ylabel("Erro quadrático médio")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(destino, dpi=150)
    plt.close()
    return destino


def salvar_curvas(modelos: list[tuple[str, NeuronioLinear]]) -> Path:
    destino = (
        Path(__file__).parent
        / "resultado"
        / f"curvas_aprendizado_{ID_EXECUCAO}.png"
    )
    destino.parent.mkdir(exist_ok=True)

    plt.figure(figsize=(9, 5))
    for nome, modelo in modelos:
        erros = np.asarray(modelo.historico_erros)
        erros_relativos = erros / erros[0]

        plt.semilogy(
            erros_relativos,
            label=f"{nome} | final: {erros_relativos[-1]:.2e}",
        )

    plt.title("Curvas de aprendizado")
    plt.xlabel("Época")
    plt.ylabel("Erro relativo")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(destino, dpi=150)
    plt.close()
    return destino


def main() -> None:
    modelos = []

    etapa_1 = executar_etapa(
        1,
        "ETAPA 1 — uma entrada: y = 2x",
        np.array([1, 2, 3, 4, 5], dtype=float),
        np.array([2, 4, 6, 8, 10], dtype=float),
        np.array([10], dtype=float),
        NeuronioLinear(taxa_aprendizado=0.01, epocas=1_500),
    )
    modelos.append(("1 entrada: y = 2x", etapa_1))

    etapa_2 = executar_etapa(
        2,
        "ETAPA 2 — peso, bias e ruído: y ≈ 3x + 5",
        np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float),
        np.array([8.2, 10.7, 14.4, 16.8, 20.3, 22.9, 26.4, 28.7]),
        np.array([10], dtype=float),
        NeuronioLinear(taxa_aprendizado=0.01, epocas=2_000),
    )
    modelos.append(("1 entrada: y ≈ 3x + 5", etapa_2))

    etapa_3 = executar_etapa(
        3,
        "ETAPA 3 — duas entradas normalizadas",
        np.array([[50, 1], [60, 2], [80, 2], [100, 3], [120, 4]], dtype=float),
        np.array([150, 200, 260, 350, 440], dtype=float),
        np.array([[150, 5]], dtype=float),
        NeuronioLinear(
            taxa_aprendizado=0.01,
            epocas=3_000,
            normalizar=True,
        ),
    )
    modelos.append(("2 entradas normalizadas", etapa_3))

    grafico = salvar_curvas(modelos)
    print(f"\nGráfico salvo em: {grafico}")


if __name__ == "__main__":
    main()
