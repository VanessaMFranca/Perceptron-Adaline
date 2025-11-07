import numpy as np
import matplotlib.pyplot as plt

# Dados de entrada (tabelas verdade)
# Entradas com termo de bias (1)
X = np.array([
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 1]
])

# Saídas desejadas (exemplo com AND, OR ou XOR)
# Troque conforme a porta lógica:
# y = np.array([0, 0, 0, 1])   # AND
# y = np.array([0, 1, 1, 1])   # OR
y = np.array([0, 1, 1, 0])     # XOR

# Modelo Perceptron
class Perceptron:
    def __init__(self, taxa_aprendizado=0.1, max_epocas=100):
        self.lr = taxa_aprendizado
        self.max_epocas = max_epocas
        self.erros = []

    def fit(self, X, y):
        # Inicializa pesos aleatoriamente
        self.w = np.random.uniform(-0.5, 0.5, X.shape[1])

        for epoca in range(self.max_epocas):
            erro_total = 0
            for i in range(X.shape[0]):
                # Saída linear
                net = np.dot(X[i], self.w)
                # Função degrau
                saida = 1 if net >= 0 else 0
                # Erro
                erro = y[i] - saida
                # Atualiza pesos
                self.w += self.lr * erro * X[i]
                erro_total += erro ** 2

            mse = erro_total / X.shape[0]
            self.erros.append(mse)
            # Critério de parada opcional
            if mse == 0:
                break

    def predict(self, X):
        net = np.dot(X, self.w)
        return np.where(net >= 0, 1, 0)

# Execução 
modelo = Perceptron(taxa_aprendizado=0.1, max_epocas=100)
modelo.fit(X, y)

# Resultados
print("Pesos finais:", modelo.w)
print("Saída predita:", modelo.predict(X))

plt.plot(modelo.erros)
plt.title("Erro MSE por Época - Perceptron")
plt.xlabel("Época")
plt.ylabel("Erro Médio Quadrático (MSE)")
plt.show()