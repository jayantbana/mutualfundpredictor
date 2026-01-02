// Form submission and prediction handling
document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('fundForm');
    const submitBtn = document.getElementById('submitBtn');
    const btnText = submitBtn.querySelector('.btn-text');
    const btnLoader = submitBtn.querySelector('.btn-loader');
    const resultsCard = document.getElementById('resultsCard');

    form.addEventListener('submit', async function(e) {
        e.preventDefault();

        // Show loading state
        submitBtn.disabled = true;
        btnText.style.display = 'none';
        btnLoader.style.display = 'inline-flex';

        // Collect form data
        const formData = {
            fund_type: document.getElementById('fund_type').value,
            return_1m: parseFloat(document.getElementById('return_1m').value),
            return_3m: parseFloat(document.getElementById('return_3m').value),
            return_6m: parseFloat(document.getElementById('return_6m').value),
            return_1y: parseFloat(document.getElementById('return_1y').value),
            return_3y: parseFloat(document.getElementById('return_3y').value),
            expense_ratio: parseFloat(document.getElementById('expense_ratio').value),
            aum: parseFloat(document.getElementById('aum').value),
            volatility: parseFloat(document.getElementById('volatility').value),
            sharpe_ratio: parseFloat(document.getElementById('sharpe_ratio').value)
        };

        try {
            // Make prediction request
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            const result = await response.json();

            if (result.success) {
                displayResults(result);
                
                // Scroll to results
                setTimeout(() => {
                    resultsCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                }, 300);
            } else {
                alert('Error: ' + result.error);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to get prediction. Please try again.');
        } finally {
            // Reset button state
            submitBtn.disabled = false;
            btnText.style.display = 'inline';
            btnLoader.style.display = 'none';
        }
    });

    function displayResults(result) {
        // Show results card
        resultsCard.style.display = 'block';

        // Update risk level
        const riskBadge = document.getElementById('riskBadge');
        riskBadge.textContent = result.risk_level;
        riskBadge.className = 'badge risk-' + result.risk_level.toLowerCase();

        // Update recommendation
        const recommendationBadge = document.getElementById('recommendationBadge');
        recommendationBadge.textContent = result.recommendation;
        recommendationBadge.className = 'badge signal-' + result.recommendation.toLowerCase();

        // Update confidence bars
        const riskConfidence = document.getElementById('riskConfidence');
        const riskConfidenceText = document.getElementById('riskConfidenceText');
        riskConfidence.style.width = result.risk_confidence + '%';
        riskConfidenceText.textContent = result.risk_confidence.toFixed(1) + '% confidence';

        const signalConfidence = document.getElementById('signalConfidence');
        const signalConfidenceText = document.getElementById('signalConfidenceText');
        signalConfidence.style.width = result.signal_confidence + '%';
        signalConfidenceText.textContent = result.signal_confidence.toFixed(1) + '% confidence';

        // Update overall confidence
        const overallConfidence = document.getElementById('overallConfidence');
        const overallConfidenceText = document.getElementById('overallConfidenceText');
        overallConfidence.style.width = result.confidence + '%';
        overallConfidenceText.textContent = result.confidence.toFixed(1) + '%';

        // Update explanation
        const explanation = document.getElementById('explanation');
        explanation.textContent = result.explanation;

        // Add animation class
        resultsCard.style.animation = 'none';
        setTimeout(() => {
            resultsCard.style.animation = 'fadeInUp 0.6s ease';
        }, 10);
    }

    // Auto-fill sample data for testing
    window.fillSampleData = function() {
        document.getElementById('fund_type').value = 'Equity';
        document.getElementById('return_1m').value = '2.5';
        document.getElementById('return_3m').value = '5.2';
        document.getElementById('return_6m').value = '8.7';
        document.getElementById('return_1y').value = '15.3';
        document.getElementById('return_3y').value = '12.5';
        document.getElementById('expense_ratio').value = '1.5';
        document.getElementById('aum').value = '5000';
        document.getElementById('volatility').value = '18.5';
        document.getElementById('sharpe_ratio').value = '1.2';
    };
});
