# -----------------------------------------------------------------------------
# Shared precision fluctuations break Markov blankets: superstatistics links
# nonadditive entropy to the free energy principle -- code accompanying the paper.
#
# Author:      Bruno Duarte Gomes <brunodgomes@ufpa.br>
# Affiliation: Laboratório de Neurofisiologia Eduardo Oswaldo Cruz, Instituto de
#              Ciências Biológicas, and Laboratório de Simulação e Biologia
#              Computacional, Centro de Computação de Alto Desempenho e
#              Inteligência Artificial, Universidade Federal do Pará (UFPA),
#              Belém, PA, Brazil
# Repository:  https://github.com/labneoc/superstatistical-markov-blankets
# Licence:     MIT (see LICENSE). Copyright (c) 2026 Bruno Duarte Gomes
# -----------------------------------------------------------------------------
"""Reorder child elements that pandoc writes out of schema order (Word tolerates
them, but strict validators do not). Usage: python fix_docx_order.py file.docx"""
import sys, zipfile, shutil, re
from lxml import etree
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
ORDER = {
    (W, "style"): "name aliases basedOn next link autoRedefine hidden uiPriority semiHidden unhideWhenUsed qFormat locked personal personalCompose personalReply rsid pPr rPr tblPr trPr tcPr tblStylePr",
    (W, "pPr"): "pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange",
    (W, "tcPr"): "cnfStyle tcW gridSpan hMerge vMerge tcBorders shd noWrap tcMar textDirection tcFitText vAlign hideMark",
    (W, "tblPr"): "tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing tblInd tblBorders shd tblLayout tblCellMar tblLook tblCaption tblDescription",
    (W, "settings"): "writeProtection view zoom removePersonalInformation removeDateAndTime doNotDisplayPageBoundaries displayBackgroundShape printPostScriptOverText printFractionalCharacterWidth printFormsData embedTrueTypeFonts embedSystemFonts saveSubsetFonts saveFormsData mirrorMargins alignBordersAndEdges bordersDoNotSurroundHeader bordersDoNotSurroundFooter gutterAtTop hideSpellingErrors hideGrammaticalErrors activeWritingStyle proofState formsDesign attachedTemplate linkStyles stylePaneFormatFilter stylePaneSortMethod documentType mailMerge revisionView trackRevisions doNotTrackMoves doNotTrackFormatting documentProtection autoFormatOverride styleLockTheme styleLockQFSet defaultTabStop autoHyphenation consecutiveHyphenLimit hyphenationZone doNotHyphenateCaps showEnvelope summaryLength clickAndTypeStyle defaultTableStyle evenAndOddHeaders bookFoldRevPrinting bookFoldPrinting bookFoldPrintingSheets drawingGridHorizontalSpacing drawingGridVerticalSpacing displayHorizontalDrawingGridEvery displayVerticalDrawingGridEvery doNotUseMarginsForDrawingGridOrigin drawingGridHorizontalOrigin drawingGridVerticalOrigin doNotShadeFormData noPunctuationKerning characterSpacingControl printTwoOnOne strictFirstAndLastChars noLineBreaksAfter noLineBreaksBefore savePreviewPicture doNotValidateAgainstSchema saveInvalidXml ignoreMixedContent alwaysShowPlaceholderText doNotDemarcateInvalidXml saveXmlDataOnly useXSLTWhenSaving saveThroughXslt showXMLTags alwaysMergeEmptyNamespace updateFields hdrShapeDefaults footnotePr endnotePr compat docVars rsids mathPr attachedSchema themeFontLang clrSchemeMapping doNotIncludeSubdocsInStats doNotAutoCompressPictures forceUpgrade captions readModeInkLockDown smartTagType schemaLibrary shapeDefaults doNotEmbedSmartTags decimalSymbol listSeparator",
    (M, "rPr"): "lit nor scr sty brk aln",
    (M, "mcPr"): "count mcJc",
}
ORDER = {f"{{{ns}}}{tag}": [f"{{{(M if (ns == M or t == 'mathPr') else W)}}}{t}" for t in v.split()] for (ns, tag), v in ORDER.items()}
def fix(xml):
    root = etree.fromstring(xml)
    for el in root.iter():
        order = ORDER.get(el.tag)
        if order:
            kids = list(el)
            rank = {t: i for i, t in enumerate(order)}
            kids_sorted = sorted(kids, key=lambda c: rank.get(c.tag, len(order)))
            if kids_sorted != kids:
                for c in kids: el.remove(c)
                for c in kids_sorted: el.append(c)
        if el.tag == f"{{{W}}}nsid":
            v = el.get(f"{{{W}}}val")
            if v and len(v) < 8: el.set(f"{{{W}}}val", v.rjust(8, "0"))
        if el.tag == f"{{{W}}}jc" and el.get(f"{{{W}}}val") == "start":
            el.set(f"{{{W}}}val", "left")
    # Word writes <m:scr/><m:sty/>; strict schemas accept only one of them
    for rpr in root.iter(f"{{{M}}}rPr"):
        if (rpr.find(f"{{{M}}}scr") is not None or rpr.find(f"{{{M}}}nor") is not None) and rpr.find(f"{{{M}}}sty") is not None:
            rpr.remove(rpr.find(f"{{{M}}}sty"))
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
path = sys.argv[1]; tmp = path + ".tmp"
with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename in ("word/document.xml", "word/styles.xml", "word/numbering.xml", "word/settings.xml"):
            data = fix(data)
        if item.filename.endswith("/"):
            continue
        zout.writestr(item, data)
shutil.move(tmp, path)
