"""Rebuild the five-paper pilot corpus. Downloads public publisher resources and BGE only."""
import os, json, re, requests, shutil
from pathlib import Path
from urllib.parse import quote
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import pymupdf, faiss
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer
ROOT=Path(os.environ.get('SCILENS_ROOT',Path(__file__).resolve().parent)).expanduser().resolve()
DIRS={k:ROOT/p for k,p in {'papers':'data/papers','xml':'data/xml','reference_figures':'data/reference_figures','reference_metadata':'data/reference_metadata','chunks':'outputs/chunks','indexes':'indexes','metadata':'outputs/metadata'}.items()}
for d in DIRS.values(): d.mkdir(parents=True,exist_ok=True)
PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"

S3_NS = {
    "s3": "http://s3.amazonaws.com/doc/2006-03-01/"
}

def list_pmc_files(paper_id):

    response = requests.get(
        PMC_BUCKET,
        params={
            "list-type": "2",
            "prefix": f"{paper_id}."
        },
        timeout=30
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    records = []

    for content in root.findall("s3:Contents", S3_NS):

        key = content.findtext(
            "s3:Key", namespaces=S3_NS
        )

        size = content.findtext(
            "s3:Size", namespaces=S3_NS
        )

        if key:
            records.append({
                "key": key,
                "size_mb": int(size or 0) / 1024**2,
                "extension": Path(key).suffix.lower()
            })

    return pd.DataFrame(records)
def download_pdf(paper_id):

    destination = DIRS["papers"] / f"{paper_id}.pdf"

    # Check existing local files
    if destination.exists():

        try:
            with pymupdf.open(destination) as doc:

                if doc.is_pdf and len(doc) > 0:
                    return destination, "Cached"

        except Exception:
            pass

    try:

        files = list_pmc_files(paper_id)

        if files.empty:
            return None, "Not available in cloud repository"

        pdfs = files[
            files["extension"] == ".pdf"
        ].copy()

        if pdfs.empty:
            return None, "No PDF available"

        # Prefer the main article over supplementary PDFs
        main_pdfs = pdfs[
            pdfs["key"].apply(
                lambda k: bool(
                    re.fullmatch(
                        rf"{paper_id}\.\d+/{paper_id}\.\d+\.pdf",
                        k
                    )
                )
            )
        ].copy()

        if main_pdfs.empty:
            return None, "Main article PDF not identified"

        main_pdfs["version"] = main_pdfs["key"].apply(
            lambda k: int(k.split("/")[0].split(".")[-1])
        )

        selected = main_pdfs.sort_values(
            "version", ascending=False
        ).iloc[0]

        if selected["size_mb"] > 50:
            return None, "Skipped: PDF exceeds 50 MB"

        url = f"{PMC_BUCKET}/{quote(selected['key'])}"

        response = requests.get(url, timeout=90)
        response.raise_for_status()

        if not response.content.startswith(b"%PDF"):
            return None, "Invalid PDF response"

        with pymupdf.open(
            stream=response.content,
            filetype="pdf"
        ) as doc:

            if len(doc) == 0:
                return None, "Empty PDF"

        destination.write_bytes(response.content)

        return destination, "Downloaded from AWS"

    except Exception as e:
        return None, str(e)
def download_reference_resources(paper_id):

    files = list_pmc_files(paper_id)

    if files.empty:
        return []

    main_xml = files[
        files["key"].apply(
            lambda k: bool(
                re.fullmatch(
                    rf"{paper_id}\.\d+/{paper_id}\.\d+\.xml",
                    k
                )
            )
        )
    ]

    if main_xml.empty:
        return []

    versions = main_xml["key"].apply(
        lambda k: int(k.split("/")[0].split(".")[-1])
    )

    xml_key = main_xml.loc[versions.idxmax(), "key"]
    folder = xml_key.split("/")[0]

    files = files[
        files["key"].str.startswith(folder + "/")
    ]

    figure_extensions = {
        ".jpg", ".jpeg", ".png", ".tif", ".tiff"
    }

    records = []

    for _, resource in files.iterrows():

        key = resource["key"]
        extension = resource["extension"]

        if key == xml_key:

            destination = DIRS["xml"] / f"{paper_id}.xml"

        elif extension in figure_extensions:

            figure_dir = DIRS["reference_figures"] / paper_id
            figure_dir.mkdir(exist_ok=True)

            destination = figure_dir / Path(key).name

        else:
            continue

        if resource["size_mb"] > 20:
            continue

        try:

            if not destination.exists():

                response = requests.get(
                    f"{PMC_BUCKET}/{quote(key)}",
                    timeout=60
                )

                response.raise_for_status()
                destination.write_bytes(response.content)

            records.append({
                "paper_id": paper_id,
                "type": "xml" if extension == ".xml" else "image",
                "key": key,
                "path": str(destination),
                "status": "Available"
            })

        except Exception as e:

            records.append({
                "paper_id": paper_id,
                "key": key,
                "status": str(e)
            })

    return records
XLINK = "{http://www.w3.org/1999/xlink}href"

def xml_text(element):

    if element is None:
        return ""

    return " ".join(
        "".join(element.itertext()).split()
    )

def parse_jats(paper_id):

    xml_path = DIRS["xml"] / f"{paper_id}.xml"

    if not xml_path.exists():
        print(f"Missing XML: {paper_id}")
        return [], [], []

    root = ET.parse(xml_path).getroot()

    # Remove XML namespaces for easier parsing
    for element in root.iter():
        if "}" in element.tag:
            element.tag = element.tag.split("}", 1)[1]

    figures = []
    tables = []
    sections = []

    # 1. Extract scientific figures and captions

    image_dir = DIRS["reference_figures"] / paper_id

    available_images = (
        list(image_dir.glob("*"))
        if image_dir.exists()
        else []
    )

    for i, fig in enumerate(root.findall(".//fig")):

        image_names = [
            g.get(XLINK) or g.get("href")
            for g in fig.findall(".//graphic")
            if g.get(XLINK) or g.get("href")
        ]

        matched_images = []

        for name in image_names:

            stem = Path(name).stem

            for path in available_images:

                if path.stem == stem:
                    matched_images.append(str(path))

        figures.append({
            "paper_id": paper_id,
            "figure_id": fig.get("id", f"fig_{i}"),
            "label": xml_text(fig.find("label")),
            "caption": xml_text(fig.find("caption")),
            "image_names": image_names,
            "image_paths": list(dict.fromkeys(matched_images)),
            "source": "publisher_xml"
        })

    # 2. Extract scientific tables

    for i, table in enumerate(
        root.findall(".//table-wrap")
    ):

        rows = []

        for row in table.findall(".//tr"):

            cells = [
                xml_text(cell)
                for cell in row
                if cell.tag in {"td", "th"}
            ]

            if cells:
                rows.append(cells)

        tables.append({
            "paper_id": paper_id,
            "table_id": table.get("id", f"table_{i}"),
            "label": xml_text(table.find("label")),
            "caption": xml_text(table.find("caption")),
            "rows": rows,
            "source": "publisher_xml"
        })

    # 3. Extract scientific sections

    for i, section in enumerate(
        root.findall(".//body//sec")
    ):

        paragraphs = [
            xml_text(p)
            for p in section.findall("./p")
        ]

        text = "\n".join(paragraphs)

        if text.strip():

            sections.append({
                "paper_id": paper_id,
                "section_id": section.get("id", f"sec_{i}"),
                "title": xml_text(section.find("title")),
                "text": text,
                "source": "publisher_xml"
            })

    return figures, tables, sections

PAPER_IDS=['PMC9177850','PMC9643479','PMC10858881','PMC11582649','PMC10796367']
if __name__=='__main__':
    # Avoid overwriting existing experiments/indexes inadvertently.
    if (DIRS['indexes']/'scientific_faiss.index').exists():
        raise SystemExit('Index already exists; use a fresh SCILENS_ROOT to rebuild.')
    reference_corpus={'figures':[],'tables':[],'sections':[]}
    metadata=[]
    for pid in PAPER_IDS:
        path,status=download_pdf(pid)
        print(pid,status)
        download_reference_resources(pid)
        f,t,s=parse_jats(pid)
        if path is None or not s: raise RuntimeError(f'Incomplete resources: {pid}')
        reference_corpus['figures']+=f; reference_corpus['tables']+=t; reference_corpus['sections']+=s
        root=ET.parse(DIRS['xml']/f'{pid}.xml').getroot()
        title=next((xml_text(e) for e in root.iter() if e.tag.rsplit('}',1)[-1]=='article-title'),pid)
        metadata.append({'paper_id':pid,'title':title})
    papers=pd.DataFrame(metadata)
    papers.to_csv(DIRS['metadata']/'literature_search.csv',index=False)
    (DIRS['reference_metadata']/'reference_corpus.json').write_text(json.dumps(reference_corpus,ensure_ascii=False,indent=2),encoding='utf-8')
    CHUNK_SIZE = 220
    CHUNK_OVERLAP = 40


    def chunk_text(text, chunk_size=220, overlap=40):

        words = text.split()

        if not words:
            return []

        if len(words) <= chunk_size:
            return [text]

        chunks = []
        step = chunk_size - overlap

        for start in range(0, len(words), step):

            end = min(start + chunk_size, len(words))

            chunks.append(
                " ".join(words[start:end])
            )

            if end >= len(words):
                break

        return chunks


    paper_metadata = papers.set_index(
        "paper_id"
    ).to_dict("index")


    def get_paper_title(paper_id):

        return paper_metadata.get(
            paper_id, {}
        ).get("title", paper_id)


    scientific_chunks = []

    # -----------------------------------------
    # 1. Scientific text sections
    # -----------------------------------------

    for section in reference_corpus["sections"]:

        chunks = chunk_text(
            section["text"],
            CHUNK_SIZE,
            CHUNK_OVERLAP
        )

        for idx, chunk in enumerate(chunks):

            scientific_chunks.append({
                "evidence_id": (
                    f"{section['paper_id']}_"
                    f"{section['section_id']}_"
                    f"chunk{idx}"
                ),
                "paper_id": section["paper_id"],
                "paper_title": get_paper_title(
                    section["paper_id"]
                ),
                "modality": "text",
                "label": section["title"],
                "text": chunk,
                "image_path": None,
                "source": "publisher_xml"
            })


    # -----------------------------------------
    # 2. Scientific figures and captions
    # -----------------------------------------

    for figure in reference_corpus["figures"]:

        scientific_chunks.append({
            "evidence_id": (
                f"{figure['paper_id']}_"
                f"{figure['figure_id']}"
            ),
            "paper_id": figure["paper_id"],
            "paper_title": get_paper_title(
                figure["paper_id"]
            ),
            "modality": "figure",
            "label": figure["label"],
            "text": figure["caption"],
            "image_path": (
                figure["image_paths"][0]
                if figure["image_paths"]
                else None
            ),
            "source": "publisher_xml"
        })


    # -----------------------------------------
    # 3. Structured scientific tables
    # -----------------------------------------

    for table in reference_corpus["tables"]:

        rows = table["rows"]

        table_text = "\n".join(
            " | ".join(str(cell) for cell in row)
            for row in rows
        )

        scientific_chunks.append({
            "evidence_id": (
                f"{table['paper_id']}_"
                f"{table['table_id']}"
            ),
            "paper_id": table["paper_id"],
            "paper_title": get_paper_title(
                table["paper_id"]
            ),
            "modality": "table",
            "label": table["label"],
            "text": (
                table["caption"]
                + "\n"
                + table_text
            ),
            "image_path": None,
            "rows": rows,
            "source": "publisher_xml"
        })


    chunks_df = pd.DataFrame(scientific_chunks)

    with open(
        DIRS["chunks"] / "scientific_chunks.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            scientific_chunks,
            f,
            indent=2,
            ensure_ascii=False
        )


    embedding_model=SentenceTransformer('BAAI/bge-small-en-v1.5',device='cpu')
    def build_embedding_text(record):

        return (
            f"Publication: {record['paper_title']}\n"
            f"Evidence type: {record['modality']}\n"
            f"Section or element: {record['label']}\n"
            f"Content: {record['text']}"
        )


    embedding_texts = [
        build_embedding_text(record)
        for record in scientific_chunks
    ]

    embeddings = embedding_model.encode(
        embedding_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype("float32")

    np.save(
        DIRS["indexes"] / "scientific_embeddings.npy",
        embeddings
    )

    print("Embedding matrix:", embeddings.shape)

    print(
        "Embedding storage:",
        f"{embeddings.nbytes / 1024**2:.2f} MB"
    )
    import faiss

    embedding_dimension = embeddings.shape[1]

    faiss_index = faiss.IndexFlatIP(
        embedding_dimension
    )

    faiss_index.add(embeddings)

    faiss.write_index(
        faiss_index,
        str(DIRS["indexes"] / "scientific_faiss.index")
    )

    print("FAISS index created successfully.")
    print("Indexed evidence:", faiss_index.ntotal)
    print("Embedding dimension:", faiss_index.d)
