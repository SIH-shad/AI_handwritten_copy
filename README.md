# my-handwriting

Type English text and get an image of it in your own handwriting, using
[DiffusionPen](https://github.com/koninik/DiffusionPen) (MIT). No training needed for a first try.

## Run in Colab
Open `colab.ipynb`, choose a GPU runtime and run the cells in order.

## Write your sample
Copy `data/text.txt` by hand with a dark pen on unlined paper. Leave clear gaps between words
and between lines. Photograph each page flat (JPG or PNG), cropped to the paper.
Name the photos in page order: `1.jpg`, `2.jpg`, ...

## Commands
    python setup_weights.py
    python cut.py                 # photos in data/pages -> data/words
    python cut.py --relabel       # after marking junk crops "#skip" in labels.tsv
    python generate.py --text "Hello from my own hand."

Your photos, word images and weights are in `.gitignore` and are not pushed.
Only use this with your own handwriting.

## Your exact letters (no GPU)
    python build_letters_page.py --letters1 a.png --letters2 b.png --digits c.png
Photos must be upright and follow the layouts in `hw/letters.py`. The result,
`out/my_handwriting.html`, holds your handwriting and is not pushed.
