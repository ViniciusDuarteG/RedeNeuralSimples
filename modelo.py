from __future__ import annotations

from pathlib import Path

import numpy as np


class NeuronioLinear:
    """Regressão linear treinada manualmente por descida do gradiente."""

    def __init__(
        self,
        taxa_aprendizado: float = 0.01,
        epocas: int = 2_000,
        normalizar: bool = False,
        seed: int | None = None,
    ) -> None:
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas
        self.normalizar = normalizar
        self.seed = seed
        self.pesos: np.ndarray | None = None
        self.bias = 0.0
        self.historico_erros: list[float] = []
        self.media: np.ndarray | None = None
        self.desvio: np.ndarray | None = None

    @staticmethod
    def _matriz(entradas: np.ndarray | list[float]) -> np.ndarray:
        matriz = np.asarray(entradas, dtype=float)
        if matriz.ndim == 1:
            matriz = matriz.reshape(-1, 1)
        return matriz

    def _preparar(self, entradas: np.ndarray, treinamento: bool) -> np.ndarray:
        if not self.normalizar:
            return entradas

        if treinamento:
            self.media = np.mean(entradas, axis=0)
            self.desvio = np.std(entradas, axis=0)
            self.desvio[self.desvio == 0] = 1.0

        if self.media is None or self.desvio is None:
            raise RuntimeError("O modelo ainda não foi treinado.")

        return (entradas - self.media) / self.desvio

    def treinar(
        self,
        entradas: np.ndarray | list[float],
        saidas: np.ndarray | list[float],
    ) -> "NeuronioLinear":
        x = self._preparar(self._matriz(entradas), treinamento=True)
        y = np.asarray(saidas, dtype=float)

        if len(x) != len(y):
            raise ValueError("Entradas e saídas devem ter o mesmo tamanho.")

        if self.pesos is None:
            gerador = np.random.default_rng(self.seed)
            self.pesos = gerador.standard_normal(x.shape[1])
            self.bias = float(gerador.standard_normal())
            self.historico_erros = []

        for _ in range(self.epocas):
            previsoes = x @ self.pesos + self.bias
            diferenca = previsoes - y
            self.historico_erros.append(float(np.mean(diferenca**2)))

            gradiente_pesos = 2 * np.mean(
                x * diferenca[:, np.newaxis], axis=0
            )
            gradiente_bias = 2 * np.mean(diferenca)

            self.pesos -= self.taxa_aprendizado * gradiente_pesos
            self.bias -= self.taxa_aprendizado * gradiente_bias

        return self

    def prever(self, entradas: np.ndarray | list[float]) -> np.ndarray:
        if self.pesos is None:
            raise RuntimeError("O modelo ainda não foi treinado.")

        x = self._preparar(self._matriz(entradas), treinamento=False)
        return x @ self.pesos + self.bias

    def salvar(self, caminho: str | Path) -> None:
        if self.pesos is None:
            raise RuntimeError("O modelo ainda não foi treinado.")

        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            caminho,
            pesos=self.pesos,
            bias=self.bias,
            historico=np.asarray(self.historico_erros),
            media=self.media if self.media is not None else np.array([]),
            desvio=self.desvio if self.desvio is not None else np.array([]),
            normalizar=self.normalizar,
        )

    def carregar(self, caminho: str | Path) -> "NeuronioLinear":
        with np.load(caminho) as dados:
            self.pesos = dados["pesos"].astype(float)
            self.bias = float(dados["bias"].item())
            self.historico_erros = dados["historico"].astype(float).tolist()
            self.normalizar = bool(dados["normalizar"].item())

            media = dados["media"]
            desvio = dados["desvio"]

            self.media = media.astype(float) if media.size else None
            self.desvio = desvio.astype(float) if desvio.size else None

        return self

