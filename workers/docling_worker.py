"""python docling_worker.py in.pdf out.json  -> {page: markdown}"""
import json, sys
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
o = PdfPipelineOptions(); o.do_ocr = True; o.do_table_structure = True
o.ocr_options = TesseractCliOcrOptions(lang=["eng", "hin"])
doc = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=o)}).convert(sys.argv[1]).document
json.dump({str(n): doc.export_to_markdown(page_no=n) for n in doc.pages}, open(sys.argv[2], "w"), ensure_ascii=False)
