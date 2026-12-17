"""Shared risk keyword filters for news indexing and report readers."""
import re

# Signals must describe an action taken against the subject. A mention of a
# policy, a company's own complaint or a shareholder's civil claim is insufficient.
AUTHORITY = r'(?:中国证券监督管理委员会|证监会|证监局|监察委员会|监委|公安机关|公安局)'
ACTIONS = {
    'failure': r'(?:被法院宣告破产|被裁定破产清算|收到.{0,16}终止上市决定书|股票被终止上市)',
    'default': r'(?:债券发生实质性违约|未能按期兑付债券本息)',
    'criminal': r'(?:被|遭).{0,14}(?:司法部|检方|检察院|美方|美国|政府机构|DOJ).{0,12}(?:起诉|指控)|'
                r'(?:被|遭|面临).{0,10}(?:刑事起诉|刑事指控|提起公诉|刑事拘留|刑事强制措施|逮捕)|'
                r'(?:司法部|检方|检察院|DOJ).{0,20}(?:提起公诉|提起刑事诉讼|提起刑事指控|起诉|指控)|收到.{0,10}刑事起诉书',
    'custody': r'被.{0,14}留置|收到.{0,14}留置通知书|采取留置措施',
    'controls': r'(?:被|遭|已|正式).{0,12}(?:列入|纳入|列为|加入).{0,18}(?:实体清单|制裁名单|出口管制清单|SDN清单)|'
                r'(?:美国商务部|美国财政部).{0,25}(?:列入|纳入).{0,12}(?:实体清单|制裁名单|出口管制清单)',
    'regulator': rf'(?:被|遭|收到).{{0,14}}{AUTHORITY}.{{0,12}}(?:立案|行政处罚决定书)|'
                 rf'{AUTHORITY}(?:决定)?对.{{1,20}}立案|收到.{{0,16}}(?:立案告知书|行政处罚决定书)|被立案调查|被立案侦查',
    'lawsuit': r'作为被告.{0,12}重大诉讼|重大诉讼.{0,12}(?:为被告|作为被告)|被提起重大诉讼|被诉重大合同纠纷',
}
ENDINGS = {
    'failure': r'撤销终止上市决定|撤销破产清算裁定',
    'default': r'已全额兑付逾期债券本息',
    'criminal': r'撤销(?:全部)?指控|撤回起诉|不起诉决定书|无罪判决|宣告无罪',
    'custody': r'解除(?:对.{1,14}的)?留置|结束留置|留置措施已解除',
    'controls': r'(?:移出|移除|撤出).{0,16}(?:实体清单|制裁名单|出口管制清单|SDN清单)|(?:实体清单|制裁名单|出口管制清单).{0,10}(?:移出|移除)',
    'regulator': r'撤销立案|终止调查|不予行政处罚决定书|撤销案件决定书',
    'lawsuit': r'重大诉讼.{0,14}(?:撤诉|已结案|终结执行)',
}
ACTION = {k: re.compile(v, re.I) for k, v in ACTIONS.items()}
END = {k: re.compile(v, re.I) for k, v in ENDINGS.items()}
SIGNAL = re.compile('|'.join([*ACTIONS.values(), *ENDINGS.values()]), re.I)

RISK = re.compile(r"诉讼|仲裁|起诉|指控|出口管制|制裁|实体清单|SDN清单|立案|留置|刑事|逮捕|公诉|终止调查|撤销案件|宣告无罪|处罚|监管措施|警示函|口头警示|公开谴责|通报批评|冻结|违约|资金占用|担保")
ROUTINE = re.compile(r"管理制度|管理办法|章程|工作细则|议事规则|会计师事务所.*评估|律师.*法律意见")
NEGATIVE = re.compile(r"(?:不存在|未发生|无重大|没有|未涉及|不涉及|未受到|未收到|未被).{0,12}?(?:诉讼|仲裁|起诉|指控|处罚|监管措施|冻结|违约|资金占用)")

def risk_clauses(text):
    # Evaluate clauses independently: a denial in one sentence must not erase another event.
    return [s.strip() for s in re.split(r'[。！？!?；;，,\n]|但是|但|然而', text or '')
            if RISK.search(s) and not ROUTINE.search(s) and not NEGATIVE.search(s)]


def candidate(text):
    return bool(risk_clauses(text))
