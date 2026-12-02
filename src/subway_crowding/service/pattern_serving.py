"""Public serving guard for a historical profile frozen after training."""
from zoneinfo import ZoneInfo

from subway_crowding.service.pattern_sequence import PatternProbabilityRecommender


class ServingPatternRecommender(PatternProbabilityRecommender):
    def recommend(self, origin, destination, when):
        if when.tzinfo is not None:
            when = when.astimezone(ZoneInfo('Asia/Seoul')).replace(tzinfo=None)
        if when.date().isoformat() <= max(self.profile.fit_dates):
            raise ValueError('과거 패턴 학습 종료일 이후의 여정만 지원합니다. 학습 기간 안의 날짜는 당시 이용 가능했던 정보로 별도 평가해야 합니다.')
        return super().recommend(origin, destination, when)
