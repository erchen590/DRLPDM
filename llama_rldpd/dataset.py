import torch

from torch.utils.data import Dataset,DataLoader


class WikiDataset(Dataset):


    def __init__(
        self,
        path,
        tokenizer,
        max_length=512,
        max_samples=1000
    ):


        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            text=f.read()


        print(
            "[Wiki chars]",
            len(text)
        )


        tokens=tokenizer(
            text,
            return_tensors="pt"
        )["input_ids"][0]


        print(
            "[Wiki tokens]",
            len(tokens)
        )


        self.data=[]


        for i in range(
            0,
            len(tokens)-max_length,
            max_length
        ):


            self.data.append(
                tokens[i:i+max_length]
            )


            if len(self.data)>=max_samples:
                break


        print(
            "[Wiki samples]",
            len(self.data)
        )


    def __len__(self):

        return len(self.data)


    def __getitem__(self,i):


        ids=self.data[i]


        return {

            "input_ids":ids,

            "labels":ids.clone()

        }


def build_loader(
        path,
        tokenizer,
        batch_size
):


    ds=WikiDataset(
        path,
        tokenizer
    )


    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True
    )