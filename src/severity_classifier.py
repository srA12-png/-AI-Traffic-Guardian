"""Estimated visual severity, not an injury diagnosis or calibrated probability."""
from dataclasses import dataclass, field


@dataclass
class SeverityResult:
    severity: str
    score: float
    breakdown: dict = field(default_factory=dict)
    description: str = ''


class SeverityClassifier:
    def __init__(self, config):
        defaults={'motion':.55,'vehicle_count':.1,'vulnerable_road_user':.2,'rollover':.15}
        self.weights={k:max(0.,config.get('weights',{}).get(k,v)) for k,v in defaults.items()}
        total=sum(self.weights.values()) or 1.
        self.weights={k:v/total for k,v in self.weights.items()}
        self.serious_threshold=config.get('thresholds',{}).get('serious',.5)
        self.moderate_threshold=config.get('thresholds',{}).get('moderate',.2)

    def classify(self, collision, crowd=None, vehicle_count=None, frame_idx=0):
        classes={o.class_name for o in collision.participants}
        rollover=collision.accident_type=='rollover' or bool(collision.evidence.get('rollover'))
        vulnerable=1. if 'person' in classes else .8 if classes & {'bicycle','motorcycle'} else 0.
        delta=max(0.,collision.evidence.get('velocity_change',0.))
        breakdown={'motion':min(1.,delta/3.),'vehicle_count':min(1.,collision.vehicle_count/4.),
                   'vulnerable_road_user':vulnerable,'rollover':float(rollover)}
        score=sum(self.weights[k]*v for k,v in breakdown.items())
        abnormal_displacement = (delta > 1. and collision.evidence.get('rotation_after_contact',0) > 90
                                 and collision.evidence.get('local_visual_response',False))
        motorcycle_knockdown = ('motorcycle' in classes and collision.vehicle_count >= 2
                                 and collision.evidence.get('contact')
                                 and collision.evidence.get('local_visual_response')
                                 and collision.evidence.get('motorcycle_reappearance_frames', 0) >= 3)
        if (rollover or abnormal_displacement or motorcycle_knockdown
                or collision.accident_type=='vehicle_pedestrian_collision' or score>=self.serious_threshold):
            severity='SERIOUS'
        elif score>=self.moderate_threshold:
            severity='MODERATE'
        else:
            severity='NORMAL'
        label=collision.accident_type.replace('_',' ')
        count=collision.vehicle_count
        count_text=f'at least {count}' if collision.count_uncertain else str(count)
        description=f'Estimated {severity.lower()} severity: {label}; {count_text} involved vehicle(s).'
        return SeverityResult(severity,round(score,4),breakdown,description)
