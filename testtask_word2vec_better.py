#how is it better than the other one?
# negative sampling (instead of softmax, which is slow, O(vocab_size))
# giant bottleneck averted
# better cost function
# faster W1 update (in vectors)
# learning rate (at first it was constant, then i tried linear decay, finally its cosine learning rate decay)

from collections import Counter
import numpy as np

#=======variables=======
embedding_dim = 100
voc_size = 10000
bat_size = 128
neg_samples = 5 #how many negative samples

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
        yield context, target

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

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def loss(pos_score, neg_score):
    return -np.mean(
        np.log(sigmoid(pos_score) + 1e-12) +
        np.sum(np.log(sigmoid(-neg_score) + 1e-12), axis=1)
    )

def forward(context_batch, W1, W2, neg_indices):
    h = np.mean(W1[context_batch], axis=1)
    return h

def backward(h, targets, neg_indices, context_batch, learning_rate, W1, W2):
    batch_size = len(targets)
    context_size = context_batch.shape[1]

    pos_vecs = W2[:, targets].T
    pos_score = np.sum(h * pos_vecs, axis=1)
    pos_grad = sigmoid(pos_score) - 1

    neg_vecs = W2[:, neg_indices]
    neg_vecs = np.transpose(neg_vecs, (1, 2, 0))

    neg_score = np.sum(h[:, None, :] * neg_vecs, axis=2)
    neg_grad = sigmoid(neg_score)

    for i in range(batch_size):
        W2[:, targets[i]] -= learning_rate * pos_grad[i] * h[i]

    for i in range(batch_size):
        for j in range(neg_samples):
            W2[:, neg_indices[i, j]] -= learning_rate * neg_grad[i, j] * h[i]

    dh = pos_grad[:, None] * pos_vecs + np.sum(neg_grad[:, :, None] * neg_vecs, axis=1)

    grad_W1 = dh / context_size

    rows = context_batch.flatten()
    grads = np.repeat(grad_W1, context_size, axis=0)

    np.add.at(W1, rows, -learning_rate * grads)

    return W1, W2

def train(tokens, word2idx, W1, W2, epochs=3, learning_rate=0.05, window_size=2, batch_size=bat_size):
    
    steps_per_epoch = len(tokens) // batch_size
    total_steps = steps_per_epoch * epochs
    
    for epoch in range(epochs):
        total_loss = 0
        total_samples = 0
        
        for i, (context_batch, target_batch) in enumerate(
            generate_batches(tokens, word2idx, window_size, batch_size)):
            
            batch_size_actual = len(target_batch)

            global_step = epoch * steps_per_epoch + i
            t = global_step / total_steps

            min_lr = 0.0001
            lr = min_lr + 0.5 * (learning_rate - min_lr) * (1 + np.cos(np.pi * t))

            neg_indices = np.random.randint(0, voc_size, size=(batch_size_actual, neg_samples))

            h = np.mean(W1[context_batch], axis=1)

            pos_vecs = W2[:, target_batch].T
            pos_score = np.sum(h * pos_vecs, axis=1)

            neg_vecs = W2[:, neg_indices]
            neg_vecs = np.transpose(neg_vecs, (1, 2, 0))
            neg_score = np.sum(h[:, None, :] * neg_vecs, axis=2)

            l = loss(pos_score, neg_score)
            
            total_loss += l * batch_size_actual
            total_samples += batch_size_actual
            
            W1, W2 = backward(h, target_batch, neg_indices, context_batch, lr, W1, W2)
            
            if i % 1000 == 0:
                print(f"Epoch {epoch}, step {i}, loss {l:.4f}, lr {lr:.6f}")
                print(most_similar("chocolate", W1, word2idx, idx2word))
        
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

with open("text8", "r") as f:
    text = f.read()

tokens = text.split()
word2idx, idx2word = build_vocab(tokens, vocab_size=voc_size)
tokens = [w for w in tokens if w in word2idx]

W1 = np.random.randn(voc_size, embedding_dim).astype(np.float32) * 0.01
W2 = np.random.randn(embedding_dim, voc_size).astype(np.float32) * 0.01

W1, W2 = train(tokens, word2idx, W1, W2, epochs=3, learning_rate=0.05, window_size=2)