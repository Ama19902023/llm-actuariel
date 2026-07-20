import json
import ollama

TOPICS = [
    "calcul VaR 99.5% portefeuille obligataire",
    "TVaR Expected Shortfall assurance",
    "copule modélisation dépendance risques",
    "théorie de la ruine probabilité",
    "processus de Poisson sinistres",
    "distribution Pareto sinistres graves",
    "loi log-normale modélisation sinistres",
    "crédibilité Bühlmann Straub tarification",
    "GLM Poisson tarification fréquence",
    "GLM Gamma tarification coût moyen",
    "XGBoost tarification assurance",
    "clustering segmentation portefeuille",
    "analyse en composantes principales actuariat",
    "régression Ridge Lasso actuariat",
    "validation croisée modèles actuariels",
    "SHAP values interprétabilité modèles",
    "backtesting modèles de risque",
    "stress testing scénarios adverses",
    "reverse stress testing assurance",
    "risk appetite framework assurance",
    "ORSA rapport interne structure",
    "plan de redressement préventif assurance",
    "liquidation ordonnée assurance",
    "fonds de garantie assurance France",
    "ACPR supervision assurance France",
    "EIOPA guidelines Solvency II",
    "IDD directive distribution assurance",
    "DDA devoir conseil assurance",
    "PRIIPs KID document information",
    "SFDR finance durable assurance",
    "taxonomie verte investissements assurance",
    "ESG critères investissement assurance",
    "risque physique climatique assurance",
    "risque transition climatique assurance",
    "TCFD reporting climatique assurance",
    "obligation catastrophe cat bond",
    "sidecars réassurance financement",
    "programme réassurance optimisation",
    "captive assurance groupe",
    "fronting réassurance structure",
    "pooling risques mutualisations",
    "mutuelle assurance gouvernance",
    "société d'assurance vie bilan",
    "compte de résultat assurance vie IFRS 17",
    "flux de trésorerie assurance vie",
    "investissement actif général assurance",
    "unité de compte gestion financière",
    "fonds euros performance rendement",
    "garantie plancher UC assurance vie",
    "effet cliquet assurance vie",
    "sortie rente capital assurance vie",
    "fiscalité assurance vie France",
    "prélèvements sociaux assurance vie",
    "loi Sapin 2 blocage rachats",
    "indice CAC 40 risque actions SII",
    "obligations souveraines risque crédit",
    "immobilier SCPI assurance investissement",
    "private equity assurance investissement",
    "infrastructure dette assurance",
    "loan participatif assurance",
    "high yield obligations assurance",
    "émergents investissement assurance",
    "hedging couverture risque change",
    "dérivés de crédit CDS assurance",
    "total return swap assurance",
    "repo opérations prise en pension",
    "collatéral gestion garanties",
]

def generer_qa(topic: str) -> dict:
    """Génère une paire Q/R sur un topic actuariel."""
    
    prompt = f"""Tu es un expert actuaire senior. Génère une question technique et sa réponse sur : {topic}

Reponds UNIQUEMENT avec ce format JSON exact :
{{"instruction": "la question", "output": "la reponse detaillee"}}"""

    response = ollama.chat(
        model='llama3.1:8b',
        messages=[{'role': 'user', 'content': prompt}]
    )
    
    content = response['message']['content']
    
    # Nettoyage des caractères problématiques
    content = content.replace('\n', ' ').replace('\r', ' ')
    content = ''.join(c for c in content if ord(c) >= 32 or c in '\t')
    
    # Extraction JSON
    start = content.find('{')
    end = content.rfind('}') + 1
    if start != -1 and end != 0:
        json_str = content[start:end]
        try:
            return json.loads(json_str)
        except:
            return None
    return None

def generer_dataset_complet(output_path: str = "data/dataset_actuariel.json"):
    """Génère le dataset complet avec Llama."""
    
    # Charge le dataset existant
    try:
        with open(output_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        print(f"✅ Dataset existant chargé : {len(dataset)} exemples")
    except:
        dataset = []
    
    # Génère de nouveaux exemples
    nouveaux = 0
    erreurs = 0
    
    for i, topic in enumerate(TOPICS):
        print(f"[{i+1}/{len(TOPICS)}] Génération sur : {topic}...")
        
        try:
            qa = generer_qa(topic)
            if qa and 'instruction' in qa and 'output' in qa:
                # Format Alpaca
                dataset.append({
                    "instruction": qa['instruction'],
                    "input": "",
                    "output": qa['output']
                })
                nouveaux += 1
                print(f"  ✅ Q: {qa['instruction'][:60]}...")
            else:
                erreurs += 1
                print(f"  ⚠️ Format invalide")
        except Exception as e:
            erreurs += 1
            print(f"  ❌ Erreur : {e}")
        
        # Sauvegarde intermédiaire tous les 10 exemples
        if (i + 1) % 10 == 0:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)
            print(f"  💾 Sauvegarde intermédiaire : {len(dataset)} exemples")
    
    # Sauvegarde finale
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Dataset final : {len(dataset)} exemples")
    print(f"  Nouveaux générés : {nouveaux}")
    print(f"  Erreurs : {erreurs}")

if __name__ == "__main__":
    generer_dataset_complet()