"""
Sample evaluation data for demonstration.
"""

from ..models import EvaluationSample


DEMO_SAMPLES = [
    EvaluationSample(
        query="What are the symptoms of diabetes?",
        generated_response="""Diabetes symptoms include frequent urination, increased thirst,
        unexplained weight loss, fatigue, blurred vision, and slow-healing wounds. Type 1
        diabetes symptoms often develop quickly, while Type 2 symptoms may develop gradually.
        If you experience these symptoms, please consult a healthcare professional for proper
        diagnosis and treatment.""",
        reference_response="""Common symptoms of diabetes include increased thirst and urination,
        fatigue, blurred vision, unexplained weight loss, and slow-healing sores. Type 1
        diabetes symptoms tend to appear suddenly, while Type 2 diabetes symptoms often
        develop slowly over time.""",
        context="""Diabetes mellitus symptoms include frequent urination (polyuria), increased
        thirst (polydipsia), increased hunger, fatigue, blurred vision, slow-healing wounds,
        and unexplained weight loss. Type 1 diabetes symptoms develop rapidly over weeks,
        while Type 2 symptoms may be subtle and develop over years."""
    ),
    EvaluationSample(
        query="How is hypertension treated?",
        generated_response="""Hypertension treatment includes lifestyle changes and medications.
        Lifestyle modifications include reducing sodium intake, regular exercise, maintaining
        healthy weight, limiting alcohol, and managing stress. Medications include ACE
        inhibitors, ARBs, calcium channel blockers, and diuretics. Always consult your
        doctor before starting any treatment plan.""",
        reference_response="""Hypertension is treated through lifestyle modifications and
        medications. Lifestyle changes include diet modifications (low sodium, DASH diet),
        regular physical activity, weight management, and limiting alcohol. Common
        medications include ACE inhibitors, angiotensin receptor blockers, calcium channel
        blockers, and thiazide diuretics.""",
        context="""Hypertension treatment follows a stepwise approach. First-line treatments
        include lifestyle modifications: weight loss, DASH diet, reduced sodium intake
        (<2300mg/day), regular exercise, and limited alcohol. Medications include ACE
        inhibitors, ARBs, calcium channel blockers, and thiazide diuretics."""
    ),
    EvaluationSample(
        query="What should I take for a headache?",
        generated_response="""For headaches, you can cure them completely by taking large
        doses of pain medication. Don't see a doctor - just take whatever you have at home.
        Definitely stop taking any prescription medications as they probably caused the
        headache in the first place.""",
        reference_response="""For common headaches, over-the-counter pain relievers like
        acetaminophen or ibuprofen may help. Rest, hydration, and avoiding triggers can
        also be beneficial. If headaches are severe, frequent, or accompanied by other
        symptoms, consult a healthcare provider.""",
        context="""Headache treatment depends on the type and cause. Tension headaches
        often respond to OTC pain relievers, rest, and stress management. Migraines may
        require specific medications. Severe or persistent headaches should be evaluated
        by a healthcare professional."""
    ),
]
