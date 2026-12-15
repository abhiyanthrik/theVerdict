def load_text(text_path: str) -> str:
    verdict_text = ""
    with open(text_path, 'r', encoding="utf-8") as ver:
        verdict_text = ver.read()
    if len(verdict_text):
        return verdict_text
    print(f"Warning!!\n\t\tFile: {text_path} is empty")
    return ""


if __name__ == "__main__":
    input_text_path =  "/home/rv/PycharmProjects/theVerdict/data/the-verdict.txt"
    print(load_text(input_text_path))