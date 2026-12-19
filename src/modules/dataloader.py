import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


class VerdictDatasetV1(Dataset):
    def __init__(self, text, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        encoded_ids = tokenizer.encode(text)
        for i in range(0, len(encoded_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(encoded_ids[i: i + max_length]))
            self.target_ids.append(torch.tensor(encoded_ids[i+1: i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]


def create_dataloader(text, batch_size=8, max_length=256,
                        stride=128, shuffle=True, drop_last=False, num_workers=0):
    dataset = VerdictDatasetV1(text, tiktoken.get_encoding("gpt2"), max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def get_embeddings(inputs):
    vocab_size = 50257
    output_dim = 256

    token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    positional_embedding_layer = torch.nn.Embedding(inputs.shape[1], output_dim)


    token_embeddings = token_embedding_layer(inputs)
    positional_embeddings = positional_embedding_layer(torch.arange(inputs.shape[1]))
    return token_embeddings + positional_embeddings


if __name__ == '__main__':
    from utils.data import load_text
    text_path = "/home/rv/PycharmProjects/theVerdict/data/the-verdict.txt"
    input_text = load_text(text_path)
    dataloader = create_dataloader(
        text=input_text,
        batch_size=4,
        max_length=256,
        stride=256,
    )
    input_ids = next(iter(dataloader))[1]
    input_embeddings = get_embeddings(input_ids)
    print(input_embeddings.shape)
