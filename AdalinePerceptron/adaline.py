import numpy as np
import matplotlib.pyplot as plt

# Dados de entrada
X = np.array([
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 1]
])

# Saídas desejadas (AND, OR, XOR)
# y = np.array([0, 0, 0, 1])   # AND
# y = np.array([0, 1, 1, 1])   # OR
y = np.array([0, 1, 1, 0])     # XOR

# Modelo Adaline
class Adaline:
    def __init__(self, taxa_aprendizado=0.01, max_epocas=500):
        self.lr = taxa_aprendizado
        self.max_epocas = max_epocas
        self.erros = []

    def fit(self, X, y):
        # Inicializa pesos aleatoriamente
        self.w = np.random.uniform(-0.5, 0.5, X.shape[1])

        for epoca in range(self.max_epocas):
            # Saída linear (sem função de ativação)
            saida = np.dot(X, self.w)
            # Erro
            erro = y - saida
            # Atualiza pesos (regra delta)
            self.w += self.lr * np.dot(X.T, erro)
            # Calcula MSE
            mse = np.mean(erro ** 2)
            self.erros.append(mse)
            # Critério de parada
            if mse < 1e-6:
                break

    def predict(self, X):
        saida = np.dot(X, self.w)
        return np.where(saida >= 0, 1, 0)

# Execução 
modelo = Adaline(taxa_aprendizado=0.01, max_epocas=500)
modelo.fit(X, y)

# Resultados
print("Pesos finais:", modelo.w)
print("Saída predita:", modelo.predict(X))

plt.plot(modelo.erros)
plt.title("Erro MSE por Época - Adaline")
plt.xlabel("Época")
plt.ylabel("Erro Médio Quadrático (MSE)")
plt.show()