from collections import Counter
import numpy as np

#=======variables=======
embedding_dim = 100
voc_size = 10000
bat_size = 128

#=======CONSTRUCTION=======
def build_vocab(tokens, vocab_size=30000):
    freq = Counter(tokens)
    most_common = freq.most_common(vocab_size)
    
    word2idx = {w:i for i,(w,_) in enumerate(most_common)}
    idx2word = {i:w for w,i in word2idx.items()}
    
    return word2idx, idx2word

def generate_cbow(tokens, word2idx, window_size=2):
    for i in range(window_size, len(tokens)-window_size):
        context = []
        for j in range(-window_size, window_size+1):
            if j != 0:
                context.append(word2idx[tokens[i+j]])
        
        target = word2idx[tokens[i]]
        yield context, target # yield - apparently good for RAM

def generate_batches(tokens, word2idx, window_size=2, batch_size=64):
    context_batch = []
    target_batch = []

    for context, target in generate_cbow(tokens, word2idx, window_size):
        context_batch.append(context)
        target_batch.append(target)

        if len(context_batch) == batch_size:
            yield np.array(context_batch), np.array(target_batch)
            context_batch, target_batch = [], []

    if context_batch:
        yield np.array(context_batch), np.array(target_batch)

#=======helperfunctions=======
def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)

def loss(y_pred, targets):
    return -np.mean(np.log(y_pred[np.arange(len(targets)), targets] + 1e-12))

def forward(context_batch, W1, W2):
    h = np.mean(W1[context_batch], axis=1)
    u = h @ W2
    y_pred = softmax(u)
    
    return h, y_pred

def backward(h, y_pred, targets, context_batch, learning_rate, W1, W2):
    batch_size = len(targets)
    context_size = context_batch.shape[1]
    
    grad = y_pred.copy()
    grad[np.arange(batch_size), targets] -= 1 #y_pred-y_true

    dW2 = h.T @ grad #W2 gradient, ∂L/∂W2 = h^T*grad

    dh = grad @ W2.T #hidden layer gradient, dh = grad*W2^T

    W2 -= learning_rate * dW2 / batch_size #W2 update, W2 = W2 - lr*dW2/batch

    for i in range(batch_size): #W1 update, !update of embeddings
        for word_idx in context_batch[i]:
            W1[word_idx] -= learning_rate * dh[i] / context_size

    return W1, W2

def train(tokens, word2idx, W1, W2, epochs=3, learning_rate=0.05, window_size=2, batch_size=bat_size):
    for epoch in range(epochs):
        total_loss = 0
        total_samples = 0
        
        for i, (context_batch, target_batch) in enumerate(
            generate_batches(tokens, word2idx, window_size, batch_size)):
            
            h, y_pred = forward(context_batch, W1, W2)
            
            l = loss(y_pred, target_batch)
            total_loss += l
            total_samples += batch_size
            
            W1, W2 = backward(h, y_pred, target_batch, context_batch, learning_rate, W1, W2)
            
            if i % 1000 == 0:
                print(f"Epoch {epoch}, step {i}, loss {l:.4f}")
                # print(most_similar("king", W1, word2idx, idx2word)) #uncomment if want to monitor personally the progress
        
        print(f"Epoch {epoch} finished. Avg loss: {total_loss / total_samples:.4f}")

    return W1, W2

# for testing
def most_similar(word, W1, word2idx, idx2word):
    if word not in word2idx:
        return f"'{word}' not in vocabulary"
    v = W1[word2idx[word]]
    norms = np.linalg.norm(W1, axis=1) #cosine similarity
    v_norm = np.linalg.norm(v)
    sims = (W1 @ v) / (norms * v_norm + 1e-9)
    best = np.argsort(-sims)[:10]
    return [idx2word[i] for i in best]

#=======START=======
#i'm using text8 dataset, so no preprocessing is needed (one long string, all lowercase, without symbols)
with open("text8", "r") as f:
    text = f.read()

tokens = text.split()
word2idx, idx2word = build_vocab(tokens, vocab_size=voc_size) #vocab
tokens = [w for w in tokens if w in word2idx] #filtration so therere only words that the model knows

W1 = np.random.randn(voc_size, embedding_dim).astype(np.float32) * 0.01 #start weights - random
W2 = np.random.randn(embedding_dim, voc_size).astype(np.float32) * 0.01

W1, W2 = train(tokens, word2idx, W1, W2, epochs=3, learning_rate=0.05, window_size=2)